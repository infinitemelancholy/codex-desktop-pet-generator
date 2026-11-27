"""Character-independent default behavior tracks with a persistent actor clock.

These authored tracks request joint rotations and support states. A rig binder
must solve target geometry/contact before visual or native acceptance. Units:
radians, normalized target height for root offsets, milliseconds for time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re


ACTION_SPECS = {
    "idle": (4000., True), "task.failed": (2200., False),
    "task.waiting": (3600., True), "task.running": (3600., True),
    "task.review": (3200., True), "expression.surprised": (1600., False),
    "expression.pout": (2400., False), "expression.shy": (2800., False),
    "gesture.hop": (1400., False), "rest.sleepy": (4200., True),
    "rest.lie": (4800., False), "rest.curl": (4200., False),
    "gesture.showcase": (3600., False), "interaction.drag.hold": (1800., True),
    "interaction.drag.release": (1200., False), "dance.turn": (4800., False),
    "dance.sway": (3200., True), "dance.clap": (3200., True),
}
DEFAULT_ACTION_IDS = ("idle",)
DEFAULT_ACTION_FPS = 60
IDLE_JOINT_BINDINGS = {
    "chestPitch": ("chest", (1., 0., 0.)), "chestRoll": ("chest", (0., 0., 1.)),
    "headYaw": ("head", (0., 1., 0.)), "headRoll": ("head", (0., 0., 1.)),
    "leftShoulder": ("leftShoulder", (0., 0., 1.)), "leftElbow": ("leftElbow", (0., 0., 1.)),
    "rightShoulder": ("rightShoulder", (0., 0., 1.)), "rightElbow": ("rightElbow", (0., 0., 1.)),
}
# Optional physical locomotion is separate from the default task-state set.
ACTION_SPECS["locomotion.run"] = (800., True)
# Explicit legacy vocabulary mapping is input translation, not actor branching.
ACTION_ALIASES = dict(failed="task.failed", waiting="task.waiting", running="task.running",
                      review="task.review", bean="expression.surprised", pout="expression.pout",
                      shy="expression.shy", hop="gesture.hop", sleepy="rest.sleepy", lie="rest.lie",
                      lump="rest.curl", showcase="gesture.showcase")
ACTION_ALIASES.update({"drag-hold": "interaction.drag.hold", "drag-release": "interaction.drag.release",
                       "op-turn": "dance.turn", "small-sway": "dance.sway", "tiptoe-clap": "dance.clap"})


def is_custom_motion_action(value):
    return isinstance(value, str) and re.fullmatch(r"(?:dance|motion)\.[a-z0-9]+(?:-[a-z0-9]+)*", value) is not None


def is_motion_action(value):
    return isinstance(value, str) and (value in ACTION_SPECS or is_custom_motion_action(value))


def semantic_action_id(value):
    action = ACTION_ALIASES.get(value, value)
    if action not in ACTION_SPECS:
        raise ValueError("Unknown single-actor semantic action: " + str(value))
    return action


def _smooth(value):
    t = min(1., max(0., value))
    return t*t*t*(10 + t*(-15 + 6*t))


def _knots(phase, points):
    for (a, x), (b, y) in zip(points, points[1:]):
        if phase <= b:
            return x + (y-x)*_smooth((phase-a)/(b-a))
    return points[-1][1]


def sample_default_action(action_id, elapsed_ms, *, clock_ms=None):
    action = semantic_action_id(action_id)
    if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
        raise ValueError("Elapsed action time must be finite and nonnegative")
    duration, loop = ACTION_SPECS[action]
    t = (elapsed_ms % duration if loop else min(elapsed_ms, duration)) / duration
    clock = float(elapsed_ms if clock_ms is None else clock_ms)
    if not math.isfinite(clock) or clock < 0:
        raise ValueError("Actor clock must be finite and nonnegative")
    joints, expression, events = {}, {}, []
    body_support_requests=[]
    root = dict(x=0., y=0., yaw=0., roll=0., localYaw=0.)
    support = dict(left="planted", right="planted")
    phase = "hold"
    pulse = math.sin(math.pi*t)**2
    if action == "idle":
        breath = (clock % duration) / duration * math.tau

        def sway(lag):
            # Delayed channels return to neutral at zero and share one loop period.
            return math.sin(breath - lag) + math.sin(lag)

        joints = dict(chestPitch=.006*(1-math.cos(breath)), chestRoll=.030*sway(0.),
                      headYaw=.025*math.sin(breath), headRoll=-.013*sway(.10),
                      leftShoulder=-.028*sway(.34), rightShoulder=-.026*sway(.52),
                      leftElbow=.013*sway(.49), rightElbow=.011*sway(.65), hairSway=.018*sway(.62))
        expression = dict(blink=max(0., 1-abs((clock % 5100)-4300)/95))
    elif action == "task.failed":
        joints = dict(headPitch=_knots(t,[(0,0),(.2,.16),(.55,.16),(1,0)]),
                      leftShoulder=.08*pulse,rightShoulder=-.08*pulse)
        root["roll"] = .015*math.sin(4*math.pi*t)*pulse
        expression["browSad"] = pulse
    elif action == "task.waiting":
        joints = dict(headYaw=.10*math.sin(math.tau*t), rightElbow=.18*(1-math.cos(math.tau*t))/2,
                      chestRoll=.015*math.sin(math.tau*t+math.pi/3))
        expression["blink"] = max(0., 1-abs(t-.72)/.025)
    elif action == "task.running":
        # Attention leads the small working gesture. Both shoes stay supported;
        # this is the host's active-work state, not physical locomotion.
        focus = _knots(t,[(0,.35),(.18,.70),(.64,.70),(.86,.35),(1,.35)])
        work = _knots(t,[(0,0),(.20,0),(.32,1),(.43,.2),(.54,.8),(.66,0),(1,0)])
        glance = _knots(t,[(0,0),(.67,0),(.78,.07),(.90,.02),(1,0)])
        joints = dict(headPitch=.035*focus,headYaw=glance,chestPitch=.018*focus,
                      rightShoulder=-.018*work,rightElbow=.14+.055*work,
                      rightWrist=.025*work,leftElbow=.08+.015*focus)
        expression = dict(eyePitch=.12*focus,eyeYaw=glance,browFocus=.4*focus,
                          blink=max(0.,1-abs(t-.84)/.028))
        phase = "focus" if t < .2 else "work" if t < .67 else "check-and-return"
        events = [dict(id="attention.focus",atMs=0),dict(id="work.gesture",atMs=.2*duration),
                  dict(id="attention.check",atMs=.67*duration)]
    elif action == "locomotion.run":
        swing = math.sin(math.tau*t)
        joints = dict(leftHip=.38*swing,rightHip=-.38*swing,
                      leftKnee=.65*max(0.,-swing),rightKnee=.65*max(0.,swing),
                      leftShoulder=-.30*swing,rightShoulder=.30*swing,chestPitch=.10)
        root["y"] = -.018*math.sin(2*math.tau*t)**2
        support = dict(left="stance" if t < .5 else "swing",right="swing" if t < .5 else "stance")
        events = [dict(id="left.strike",atMs=0),dict(id="right.strike",atMs=duration/2)]
    elif action == "task.review":
        joints = dict(headPitch=.06+.035*math.sin(math.tau*t), rightElbow=.65,
                      rightShoulder=-.12,leftElbow=.12)
        expression = dict(eyeYaw=.18*math.sin(math.tau*t),browFocus=.35)
    elif action == "expression.surprised":
        lift = _knots(t,[(0,0),(.12,1),(.30,.8),(.75,.5),(1,0)])
        joints = dict(leftShoulder=-.20*lift,rightShoulder=.20*lift,leftElbow=.48*lift,rightElbow=.48*lift)
        expression = dict(eyesWide=lift,mouthOpen=.6*lift)
    elif action == "expression.pout":
        joints = dict(headYaw=_knots(t,[(0,0),(.25,-.16),(.75,-.16),(1,0)]),chestRoll=.025*pulse)
        expression = dict(cheekPuff=pulse,browAngry=.45*pulse)
    elif action == "expression.shy":
        joints = dict(headPitch=.12*pulse,headYaw=.08*pulse,leftElbow=.30*pulse,rightElbow=.36*pulse)
        expression = dict(blush=pulse,eyePitch=.2*pulse)
    elif action == "gesture.hop":
        crouch = _knots(t,[(0,0),(.22,1),(.38,0),(.72,0),(.84,.65),(1,0)])
        air = max(0., math.sin(math.pi*(t-.28)/.44)) if .28 <= t <= .72 else 0.
        root["y"] = .025*crouch-.12*air
        joints = dict(leftKnee=.22*crouch,rightKnee=.22*crouch,leftElbow=.12*air,rightElbow=.12*air)
        support = dict(left="air" if .28 < t < .72 else "planted",right="air" if .28 < t < .72 else "planted")
        phase = "anticipation" if t < .28 else "air" if t < .72 else "landing"
        events = [dict(id="takeoff",atMs=.28*duration),dict(id="land",atMs=.72*duration)]
    elif action == "rest.sleepy":
        nod = _knots(t,[(0,.02),(.20,.03),(.65,.19),(.77,.05),(1,.02)])
        joints = dict(headPitch=nod,chestPitch=.04)
        expression = dict(eyelid=.55+.35*nod/.19)
    elif action in ("rest.lie", "rest.curl"):
        curl=action=="rest.curl"
        lower=_knots(t,[(0,0),(.12,.12),(.35,.62),(.50,1),(.68,1),(.85,.30),(1,0)])
        fold=_knots(t,[(0,0),(.12,.18),(.35,.55),(.50,1),(.68,1),(.82,.45),(1,0)])
        turn=_knots(t,[(0,0),(.12,0),(.35,.52),(.50,1),(.68,1),(.85,.34),(1,0)])
        root.update(y=.16*lower,roll=1.45*turn,localYaw=(.20 if curl else .12)*turn)
        # Separate pelvis, thorax, head, arm and two-leg timing creates an
        # articulated pose. No scaling or per-vertex world position overrides.
        joints=dict(chestRoll=(-.10 if curl else -.06)*fold,
                    chestPitch=(.045 if curl else .025)*fold,
                    headRoll=(.08 if curl else .05)*fold,headPitch=.015*fold,
                    leftHip=(1.02 if curl else .32)*fold,rightHip=(.86 if curl else .24)*fold,
                    leftKnee=(1.48 if curl else .70)*fold,rightKnee=(1.20 if curl else .52)*fold,
                    leftAnkle=-.20*fold,rightAnkle=-.14*fold,
                    leftShoulder=-.42*fold,rightShoulder=.35*fold,
                    leftElbow=-.92*fold,rightElbow=.78*fold,
                    leftWrist=.16*fold,rightWrist=-.12*fold)
        expression["eyelid"]=_knots(t,[(0,0),(.35,.45),(.50,.90),(.68,.90),(.84,.15),(1,0)])
        support = dict(left="body-support-request",right="body-support-request")
        phase="prepare" if t<.12 else "lower-and-turn" if t<.35 else "settle" if t<.50 else "hold" if t<.68 else "recover"
        state='establish' if t<.50 else 'hold' if t<.68 else 'release'
        support_progress = _smooth(t/.50) if t < .50 else 1. if t < .68 else 1.-_smooth((t-.68)/.32)
        body_support_requests=[dict(region=region,state=state,anchorId=action+'.'+region,
                                    constraintKind='support' if region in ('head','torso') else 'nonpenetration',
                                    requiresRegisteredMeshAnchor=True,supportProgress=support_progress,bodySupportPassed=False)
                               for region in ('head','torso','hair','skirt')]
        events=[dict(id='lower.begin',atMs=.12*duration),dict(id='side.settle',atMs=.50*duration),
                dict(id='recover.begin',atMs=.68*duration),dict(id='standing.recovered',atMs=duration)]
    elif action == "gesture.showcase":
        lead = _knots(t,[(0,0),(.15,1),(.65,1),(1,0)])
        response = _knots(t,[(0,0),(.22,0),(.45,1),(.72,1),(1,0)])
        joints = dict(headYaw=-.10*lead,rightShoulder=.46*response,rightElbow=.32*response,leftElbow=.10*lead)
        expression["smile"] = lead
        phase = "look" if t < .22 else "present" if t < .72 else "return"
    elif action == "interaction.drag.hold":
        root["roll"] = .035*math.sin(clock/duration*math.tau)
        joints = dict(leftShoulder=-.18,rightShoulder=.18,leftKnee=.15,rightKnee=.10)
        support = dict(left="held",right="held")
        expression["eyesWide"] = .25
    elif action == "interaction.drag.release":
        settle = math.exp(-5*t)*math.sin(3*math.pi*t)*(1-_smooth(t))
        root["y"] = -.035*max(0.,settle)
        joints = dict(leftKnee=.18*abs(settle),rightKnee=.18*abs(settle),headPitch=-.05*settle)
        phase = "landing" if t < .4 else "recover"
        events = [dict(id="release",atMs=0),dict(id="settled",atMs=duration)]
    elif action == "dance.turn":
        turn = _knots(t,[(0,0),(.15,0),(.82,1),(1,1)])
        root["yaw"] = math.tau*turn
        joints = dict(headYaw=.12*math.sin(math.tau*t)*pulse,
                      leftElbow=.25*pulse,rightElbow=.25*pulse)
        support = dict(left="pivot-request" if t < .5 else "step-request",right="step-request" if t < .5 else "pivot-request")
        phase = "anticipation" if t < .15 else "turn" if t < .82 else "recover"
    elif action == "dance.sway":
        wave = math.sin(math.tau*t)
        root["roll"] = .035*wave
        joints = dict(chestRoll=.025*wave,headRoll=-.025*math.sin(math.tau*t-.3),
                      leftElbow=.2+.08*wave,rightElbow=.2-.08*wave)
    elif action == "dance.clap":
        close = _knots(t,[(0,0),(.18,.2),(.28,1),(.34,1),(.48,.1),(.62,1),(.68,1),(.85,0),(1,0)])
        joints = dict(leftShoulder=-.2*close,rightShoulder=.2*close,leftElbow=.85*close,rightElbow=.85*close)
        lift = _knots(t,[(0,0),(.22,1),(.72,1),(1,0)])
        root["y"] = -.012*lift
        support = {side:dict(state="toe-anchor-request",heelRiseHeight=.012*lift)
                   for side in ("left","right")}
        phase = "contact-request" if .28 <= t <= .34 or .62 <= t <= .68 else "prepare-or-release"
        events = [dict(id="palm.contact.request",atMs=.28*duration),dict(id="palm.contact.request",atMs=.62*duration)]
    return dict(schema="petgen-default-motion-v1", actionId=action, clockMs=clock,
                actionElapsedMs=float(elapsed_ms), durationMs=duration, loop=loop, phase=phase,
                root=root,joints=joints,expression=expression,support=support,events=events,
                source="authored-default", contactPassed=False, fullActionPassed=False,
                secondaryClockMs=clock, accessoryMotionSource="persistent-secondary-rig",
                bodySupportRequests=body_support_requests)


@dataclass
class MotionClock:
    """Actor time never resets; bridges blend values with a smooth quintic weight.

    Full pose velocity/contact conditioning belongs to the rig/transition layer.
    A smooth blend weight alone does not certify C2 motion for moving endpoints.
    """
    clock_ms: float = 0.
    action_id: str = "idle"
    action_start_ms: float = 0.
    bridge_ms: float = 240.
    _outgoing: dict | None = field(default=None, repr=False)
    _switch_ms: float = field(default=0., repr=False)

    def set_action(self, action_id):
        action = semantic_action_id(action_id)
        if action != self.action_id:
            self._outgoing = self.sample()
            self.action_id = action
            self.action_start_ms = self.clock_ms
            self._switch_ms = self.clock_ms

    def advance(self, delta_ms):
        if not math.isfinite(delta_ms) or delta_ms < 0:
            raise ValueError("Clock advance must be finite and nonnegative")
        self.clock_ms += delta_ms
        return self.sample()

    def sample(self):
        result = sample_default_action(self.action_id,self.clock_ms-self.action_start_ms,clock_ms=self.clock_ms)
        if self._outgoing is not None:
            elapsed = self.clock_ms-self._switch_ms
            mix = _smooth(elapsed/self.bridge_ms)
            for domain in ("root", "joints", "expression"):
                before, after = self._outgoing[domain], result[domain]
                result[domain] = {name: before.get(name,0.)*(1-mix)+after.get(name,0.)*mix for name in before.keys() | after.keys()}
            result["bridge"] = dict(elapsedMs=elapsed,durationMs=self.bridge_ms,weight=mix,
                                    method="quintic-value-blend",contactPassed=False)
            if elapsed >= self.bridge_ms:
                self._outgoing = None
        return result


def default_action_tracks(*, fps=DEFAULT_ACTION_FPS, cycles=2):
    """Compile the standing idle into portable numeric data."""
    if not math.isfinite(fps) or fps <= 0 or not isinstance(cycles,int) or cycles < 1:
        raise ValueError("Positive FPS and integer cycle count required")
    actions = {}
    for action in DEFAULT_ACTION_IDS:
        duration,loop = ACTION_SPECS[action]
        length = duration*(cycles if loop else 1)
        count = math.ceil(length*fps/1000)
        times = [min(i*1000/fps,length) for i in range(count+1)]
        actions[action] = dict(durationMs=length,loop=loop,frames=[sample_default_action(action,t) for t in times])
    return dict(schema="petgen-default-action-library-v1",actions=actions,
                defaultActionCount=len(DEFAULT_ACTION_IDS),actionCount=len(actions),
                sampleRate=fps,
                source="authored-default",requiresReference=False,
                requiresCompanion=False,fullActionPassed=False)


def bind_rig_sample(rig, sample, channel_bindings, *, image_height):
    """Map semantic channels to arbitrary rig joints, then run fixed-length FK.

    bindings maps channel names to {joint: target-name, axis:[x,y,z]}. Root
    translation is in target-height units. Unbound channels are reported so a
    caller cannot silently call a partially bound action complete. Standing
    idle recognizes conventional joint names and can use an optional hair root.
    """
    import numpy as np
    from .rig import forward_kinematics

    names = list(rig["joint_names"])
    idle = sample.get("actionId") == "idle"
    if idle:
        defaults = {channel: dict(joint=joint, axis=axis) for channel, (joint, axis) in IDLE_JOINT_BINDINGS.items()
                    if joint in names}
        hair_root = next((name for name in ("hairRoot", "hair") if name in names), None)
        if hair_root is not None:
            defaults["hairSway"] = dict(joint=hair_root, axis=(0., 0., 1.))
        channel_bindings = {**defaults, **channel_bindings}
    rotations = np.broadcast_to(np.eye(3), (len(names),3,3)).copy()
    unbound = []
    for channel, angle in sample["joints"].items():
        binding = channel_bindings.get(channel)
        if binding is None:
            if not idle or channel != "hairSway":
                unbound.append(channel)
            continue
        axis = np.asarray(binding["axis"],float)
        norm = float(np.linalg.norm(axis))
        if axis.shape != (3,) or not np.isfinite(axis).all() or norm <= 0:
            raise ValueError("Joint rotation axis must be finite and nonzero")
        axis /= norm
        x,y,z = axis
        skew = np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
        matrix = np.eye(3)+math.sin(angle)*skew+(1-math.cos(angle))*(skew@skew)
        index = names.index(binding["joint"])
        rotations[index] = rotations[index]@matrix
    # The root's rotation participates in the same FK hierarchy.
    root_index = list(rig["joint_parents"]).index(-1)
    yaw, roll = sample["root"]["yaw"], sample["root"]["roll"]
    cy,sy,cr,sr = math.cos(yaw),math.sin(yaw),math.cos(roll),math.sin(roll)
    local_yaw=sample["root"].get("localYaw",0.)
    cl,sl=math.cos(local_yaw),math.sin(local_yaw)
    root_rotation = np.array([[cy,0.,sy],[0.,1.,0.],[-sy,0.,cy]])@np.array([[cr,-sr,0.],[sr,cr,0.],[0.,0.,1.]])@np.array([[cl,0.,sl],[0.,1.,0.],[-sl,0.,cl]])
    rotations[root_index] = root_rotation@rotations[root_index]
    translation = np.array([sample["root"]["x"],sample["root"]["y"],0.])*image_height
    positions, world = forward_kinematics(rig,rotations,root_translation=translation)
    support_requests = {}
    for side,request in sample["support"].items():
        if isinstance(request,dict) and "heelRiseHeight" in request:
            support_requests[side] = {key:value for key,value in request.items() if key != "heelRiseHeight"}
            support_requests[side]["heelRise"] = request["heelRiseHeight"]*image_height
        else:
            support_requests[side] = request
    return dict(jointPositions=positions.tolist(),jointRotations=world.tolist(),localRotations=rotations.tolist(),
                clockMs=sample["clockMs"],secondaryClockMs=sample["secondaryClockMs"],
                unboundChannels=unbound,supportRequests=support_requests,
                bodySupportRequests=sample.get('bodySupportRequests',[]),contactPassed=False)
