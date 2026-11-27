"""Reachable semantic edges and moving-endpoint P/V/A Hermite transitions.

The actor clock is monotonic. A bridge targets the incoming trajectory at the
same absolute endpoint clock and joins its actual position/velocity/acceleration.
Geometry, foot support and collision remain the rig's separate acceptance gates.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .motion import (ACTION_SPECS, DEFAULT_ACTION_IDS, bind_rig_sample,
                     is_custom_motion_action, sample_default_action, semantic_action_id)


DOMAINS = ("root", "joints", "expression")
DRAG_HOLD = "interaction.drag.hold"
DRAG_RELEASE = "interaction.drag.release"


def reachable_edges(action_ids=DEFAULT_ACTION_IDS):
    """Derive the registry from the outfit's available runtime action IDs."""
    actions = tuple(dict.fromkeys(value if is_custom_motion_action(value) else semantic_action_id(value)
                                  for value in action_ids))
    drag = {DRAG_HOLD, DRAG_RELEASE}
    reachable = actions if drag.issubset(actions) else [action for action in actions if action not in drag]
    edges = []
    for source in reachable:
        for destination in reachable:
            if source == destination:
                continue
            if destination == DRAG_RELEASE:
                triggers = ["drag-end"] if source == DRAG_HOLD else []
            elif source == DRAG_HOLD:
                triggers = []
            elif destination == DRAG_HOLD:
                triggers = ["drag-start"]
            elif source == DRAG_RELEASE:
                triggers = ["release-complete"]
            else:
                triggers = ["scheduler", "input"]
            if triggers:
                edges.append(dict(fromAction=source,toAction=destination,triggers=triggers,
                                  kind="moving-hermite",clockPolicy="preserve-actor-clock",
                                  supportPassed=False,collisionPassed=False))
    return dict(schema="petgen-reachable-edges-v1",actionIds=list(actions),reachableEdges=edges)


def _procedural_action_id(value):
    if is_custom_motion_action(value) and value not in ACTION_SPECS:
        raise ValueError(f"Authored action {value} requires its compiled motion clip")
    return semantic_action_id(value)


def flatten_pose(sample):
    return {f"{domain}.{name}":float(value) for domain in DOMAINS
            for name,value in sample[domain].items()}


def trajectory_jet(action_id, start_clock_ms, clock_ms, *, difference_ms=.1):
    """Finite-difference an actual default trajectory in units per millisecond.

    Central five-point differences are used away from its start. At a new action
    start, forward differences stay inside the supported nonnegative timeline.
    These numerical endpoint estimates are retained in bridge evidence.
    """
    action_id = _procedural_action_id(action_id)
    elapsed = clock_ms-start_clock_ms
    h = difference_ms
    if elapsed < 0 or not math.isfinite(clock_ms) or h <= 0:
        raise ValueError("A trajectory jet needs a valid clock and positive difference step")
    offsets = [-2,-1,0,1,2] if elapsed >= 2*h else [0,1,2,3,4]
    poses = [flatten_pose(sample_default_action(action_id,elapsed+index*h,clock_ms=clock_ms+index*h)) for index in offsets]
    channels = sorted(set().union(*(row.keys() for row in poses)))
    values = np.array([[row.get(channel,0.) for channel in channels] for row in poses])
    if offsets[0] < 0:
        position = values[2]
        velocity = (values[0]-8*values[1]+8*values[3]-values[4])/(12*h)
        acceleration = (-values[0]+16*values[1]-30*values[2]+16*values[3]-values[4])/(12*h*h)
    else:
        position = values[0]
        velocity = (-25*values[0]+48*values[1]-36*values[2]+16*values[3]-3*values[4])/(12*h)
        acceleration = (35*values[0]-104*values[1]+114*values[2]-56*values[3]+11*values[4])/(12*h*h)
    return {name:(float(p),float(v),float(a)) for name,p,v,a in zip(channels,position,velocity,acceleration)}


class QuinticHermiteBridge:
    """A six-condition polynomial per channel, including moving endpoints."""
    def __init__(self, start_clock_ms, duration_ms, start_jet, end_jet):
        if not math.isfinite(duration_ms) or duration_ms <= 0 or not math.isfinite(start_clock_ms):
            raise ValueError("Finite start and positive bridge duration required")
        self.start_clock_ms = float(start_clock_ms)
        self.duration_ms = float(duration_ms)
        self.channels = sorted(start_jet.keys() | end_jet.keys())
        before = np.array([start_jet.get(name,(0.,0.,0.)) for name in self.channels],float)
        after = np.array([end_jet.get(name,(0.,0.,0.)) for name in self.channels],float)
        if before.shape != (len(self.channels),3) or after.shape != before.shape or not np.isfinite([before,after]).all():
            raise ValueError("Each bridge channel requires finite P/V/A endpoints")
        duration = self.duration_ms
        c0,c1,c2 = before[:,0],before[:,1]*duration,before[:,2]*duration**2/2
        delta_p = after[:,0]-c0-c1-c2
        delta_v = after[:,1]*duration-c1-2*c2
        delta_a = after[:,2]*duration**2-2*c2
        self.coefficients = np.stack([c0,c1,c2,10*delta_p-4*delta_v+delta_a/2,
                                      -15*delta_p+7*delta_v-delta_a,
                                      6*delta_p-3*delta_v+delta_a/2],axis=1)
        self.start_jet = copy.deepcopy(start_jet)
        self.end_jet = copy.deepcopy(end_jet)

    def jet(self, clock_ms):
        t = min(1.,max(0.,(clock_ms-self.start_clock_ms)/self.duration_ms))
        powers = np.array([t**i for i in range(6)])
        first = np.array([0.]+[i*t**(i-1) for i in range(1,6)])/self.duration_ms
        second = np.array([0.,0.]+[i*(i-1)*t**(i-2) for i in range(2,6)])/self.duration_ms**2
        values = np.stack([self.coefficients@powers,self.coefficients@first,self.coefficients@second],axis=1)
        return {name:tuple(float(value) for value in row) for name,row in zip(self.channels,values)}

    def record(self):
        return dict(startClockMs=self.start_clock_ms,endClockMs=self.start_clock_ms+self.duration_ms,
                    durationMs=self.duration_ms,channels=self.channels,
                    coefficients=self.coefficients.tolist(),startPVA=self.start_jet,endPVA=self.end_jet,
                    method="quintic-hermite-moving-endpoints",derivativeTimeUnit="millisecond")


class TransitionController:
    """One actor clock with explicit drag capture, landing and automatic resume.

    Scheduler/input requests during drag update the resume action without
    releasing the drag. Drag-end plays release, then resumes at the exact
    release-complete boundary even when advance steps cross that boundary.
    """
    def __init__(self, action_id="idle", *, bridge_ms=240., action_ids=DEFAULT_ACTION_IDS):
        self.registry = reachable_edges(action_ids)
        for action in self.registry["actionIds"]:
            _procedural_action_id(action)
        self.action_id = _procedural_action_id(action_id)
        if self.action_id not in self.registry["actionIds"] or self.action_id in (DRAG_HOLD,DRAG_RELEASE):
            raise ValueError("Initial action must be an enabled ordinary behavior")
        if not math.isfinite(bridge_ms) or bridge_ms <= 0:
            raise ValueError("Positive finite bridge duration required")
        self.clock_ms = 0.
        self.action_start_ms = 0.
        self.bridge_ms = float(bridge_ms)
        self.bridge = None
        self.resume_action = None
        self.history = []

    def _jet(self):
        if self.bridge is not None and self.clock_ms < self.bridge.start_clock_ms+self.bridge.duration_ms:
            return self.bridge.jet(self.clock_ms)
        return trajectory_jet(self.action_id,self.action_start_ms,self.clock_ms)

    def request_action(self, action_id, *, trigger="scheduler"):
        destination = _procedural_action_id(action_id)
        if destination not in self.registry["actionIds"]:
            raise ValueError("Action is not enabled in this controller")
        if destination == self.action_id:
            return dict(changed=False,clockMs=self.clock_ms)
        if self.action_id in (DRAG_HOLD,DRAG_RELEASE) and trigger in ("scheduler","input") and destination not in (DRAG_HOLD,DRAG_RELEASE):
            self.resume_action = destination
            return dict(changed=False,deferred=True,resumeAction=destination,clockMs=self.clock_ms)
        edge = next((edge for edge in self.registry["reachableEdges"]
                     if edge["fromAction"] == self.action_id and edge["toAction"] == destination and trigger in edge["triggers"]),None)
        if edge is None:
            raise ValueError(f"Unreachable transition: {self.action_id} -> {destination} ({trigger})")
        source = self.action_id
        start_jet = self._jet()
        # Incoming action begins now, so its actual trajectory at bridge end is
        # evaluated at duration, not at an unrelated zero/rest pose.
        end_jet = trajectory_jet(destination,self.clock_ms,self.clock_ms+self.bridge_ms)
        self.bridge = QuinticHermiteBridge(self.clock_ms,self.bridge_ms,start_jet,end_jet)
        self.action_id = destination
        self.action_start_ms = self.clock_ms
        record = dict(fromAction=source,toAction=destination,trigger=trigger,**self.bridge.record())
        self.history.append(record)
        return dict(changed=True,clockMs=self.clock_ms,bridge=record)

    def begin_drag(self):
        if self.action_id == DRAG_HOLD:
            return dict(changed=False,clockMs=self.clock_ms)
        if self.action_id != DRAG_RELEASE:
            self.resume_action = self.action_id
        return self.request_action(DRAG_HOLD,trigger="drag-start")

    def end_drag(self):
        return self.request_action(DRAG_RELEASE,trigger="drag-end")

    def advance(self, delta_ms):
        if not math.isfinite(delta_ms) or delta_ms < 0:
            raise ValueError("Actor clock advances must be finite and nonnegative")
        target_clock = self.clock_ms+delta_ms
        if self.action_id == DRAG_RELEASE:
            release_end = self.action_start_ms+ACTION_SPECS[DRAG_RELEASE][0]
            if target_clock >= release_end:
                self.clock_ms = release_end
                resume = self.resume_action or "idle"
                self.resume_action = None
                self.request_action(resume,trigger="release-complete")
        self.clock_ms = target_clock
        return self.sample()

    def sample(self):
        result = sample_default_action(self.action_id,self.clock_ms-self.action_start_ms,clock_ms=self.clock_ms)
        if self.bridge is not None:
            if self.clock_ms < self.bridge.start_clock_ms+self.bridge.duration_ms:
                for name,(position,_,_) in self.bridge.jet(self.clock_ms).items():
                    domain,channel = name.split(".",1)
                    result[domain][channel] = position
                result["transition"] = dict(method="quintic-hermite-moving-endpoints",
                                            startClockMs=self.bridge.start_clock_ms,durationMs=self.bridge.duration_ms,
                                            supportPassed=False,collisionPassed=False)
            else:
                self.bridge = None
        result["resumeAction"] = self.resume_action
        result["secondaryClockMs"] = self.clock_ms
        return result


def compile_transition_tracks(rig, bindings, from_action, to_action, source_time_ms,
                              target_time_ms, duration_ms, *, image_height,
                              sample_ms=1000/30, actor_clock_ms=None):
    """Compile a real rig-bound bridge into the normal motion frame contract.

    source_time_ms is the outgoing trajectory phase at bridge start;
    target_time_ms is the incoming phase at bridge END. Absolute actor time
    advances independently. Frames carry localRotations and world matrices,
    ready for the same offline FK sampler used by normal action clips.
    Foot/contact conditioning is intentionally left to the actual support layer.
    """
    source,target = _procedural_action_id(from_action),_procedural_action_id(to_action)
    if (not all(math.isfinite(value) and value>=0 for value in (source_time_ms,target_time_ms))
            or not math.isfinite(sample_ms) or sample_ms<=0
            or not math.isfinite(image_height) or image_height<=0):
        raise ValueError("Transition phases/height/sample interval must be valid")
    clock = float(source_time_ms if actor_clock_ms is None else actor_clock_ms)
    if not math.isfinite(clock) or clock<0:
        raise ValueError("Absolute actor clock must be finite and nonnegative")
    source_start=clock-source_time_ms
    target_start=clock+duration_ms-target_time_ms
    start_jet=trajectory_jet(source,source_start,clock)
    end_jet=trajectory_jet(target,target_start,clock+duration_ms)
    bridge=QuinticHermiteBridge(clock,duration_ms,start_jet,end_jet)

    def semantic_sample(relative):
        incoming_phase=max(0.,target_time_ms-duration_ms+relative)
        result=sample_default_action(target,incoming_phase,clock_ms=clock+relative)
        for name,(position,_,_) in bridge.jet(clock+relative).items():
            domain,channel=name.split(".",1)
            result[domain][channel]=position
        result["actionElapsedMs"]=relative
        result["sourceActionId"]=source
        result["targetActionId"]=target
        return result

    def world_matrix(sample):
        bound=bind_rig_sample(rig,sample,bindings,image_height=image_height)
        matrices=np.broadcast_to(np.eye(4),(len(rig["joint_names"]),4,4)).copy()
        matrices[:,:3,:3]=bound["jointRotations"]
        matrices[:,:3,3]=bound["jointPositions"]
        return bound,matrices.transpose(0,2,1).reshape(-1,16)

    frames=[]
    for time in np.linspace(0.,duration_ms,math.ceil(duration_ms/sample_ms)+1):
        semantic=semantic_sample(float(time))
        bound,matrices=world_matrix(semantic)
        frames.append(dict(timeMs=float(time),clockMs=clock+float(time),secondaryClockMs=clock+float(time),
                           localRotations=bound["localRotations"],jointMatrices=matrices.tolist(),
                           support=bound["supportRequests"],expression=semantic["expression"],
                           unboundChannels=bound["unboundChannels"]))

    # Boundary evidence differentiates real world FK matrices on each side,
    # rather than proving only the scalar blend-weight derivatives.
    h=.125
    def matrix_jet(function,origin,side):
        values=np.array([function(origin+side*i*h) for i in range(5)])
        return (values[0],side*(-25*values[0]+48*values[1]-36*values[2]+16*values[3]-3*values[4])/(12*h),
                (35*values[0]-104*values[1]+114*values[2]-56*values[3]+11*values[4])/(12*h*h))
    def source_matrices(relative):
        return world_matrix(sample_default_action(source,source_time_ms+relative,clock_ms=clock+relative))[1]
    def target_matrices(relative):
        return world_matrix(sample_default_action(target,target_time_ms+relative-duration_ms,clock_ms=clock+relative))[1]
    def bridge_matrices(relative):return world_matrix(semantic_sample(relative))[1]
    start_before=matrix_jet(source_matrices,0.,-1 if source_time_ms>=4*h else 1)
    start_after=matrix_jet(bridge_matrices,0.,1)
    end_before=matrix_jet(bridge_matrices,duration_ms,-1)
    end_after=matrix_jet(target_matrices,duration_ms,1)
    evidence={}
    for label,before,after in (("start",start_before,start_after),("end",end_before,end_after)):
        errors=[float(np.max(np.abs(a-b))) for a,b in zip(before,after)]
        evidence[label]=dict(positionMatrixError=errors[0],velocityMatrixErrorPerMs=errors[1],
                             accelerationMatrixErrorPerMs2=errors[2])
    children=np.flatnonzero(np.asarray(rig["joint_parents"])>=0)
    parents=np.asarray(rig["joint_parents"])[children]
    fixed_lengths=np.linalg.norm(np.asarray(rig["joint_offsets"])[children],axis=1)
    bone_error=0.
    for frame in frames:
        positions=np.asarray(frame["jointMatrices"])[:,12:15]
        bone_error=max(bone_error,float(np.max(np.abs(np.linalg.norm(positions[children]-positions[parents],axis=1)-fixed_lengths),initial=0.)))
    return dict(schema="petgen-transition-track-v1",fromAction=source,toAction=target,
                sourceTimeMs=float(source_time_ms),targetTimeMs=float(target_time_ms),
                startClockMs=clock,endClockMs=clock+duration_ms,durationMs=float(duration_ms),loop=False,
                frames=frames,bridge=bridge.record(),pvaEvidence=dict(
                    scope="continuous-hermite-through-world-fk-before-sampling-and-support",
                    differenceMs=h,worldMatrixBoundaries=evidence),
                fixedBoneMaxError=bone_error,secondaryClockPolicy="continuous-actor-clock",
                rigBound=True,runtimeSamplerC2Passed=False,
                supportPassed=False,collisionPassed=False,fullActionPassed=False)
