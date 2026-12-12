"""Bake model-specific arm contact adjustments into a standard VRM Animation."""
import argparse
from bisect import bisect_left, bisect_right
from copy import deepcopy
import json
import math
from pathlib import Path
from shutil import copytree
import struct
from tempfile import TemporaryDirectory

from .project import SKILL_ROOT, sha256
from .vrm_library import build, parse_glb, verify
from .vrm_part_review import OPEN_PLAYER, _review_page
from .windows_paths import copyfile, native


RATE = 60
AUTHORING_BATCH = 24
BONES = tuple(side + joint for side in ('left', 'right') for joint in ('UpperArm', 'LowerArm', 'Hand'))
PARENT_BONES = {
    side + joint: parents
    for side in ('left', 'right')
    for joint, parents in {
        'UpperArm': (side+'Shoulder', 'upperChest', 'chest', 'spine', 'hips'),
        'LowerArm': (side+'UpperArm', side+'Shoulder', 'upperChest', 'chest', 'spine', 'hips'),
        'Hand': (side+'LowerArm', side+'UpperArm', side+'Shoulder', 'upperChest', 'chest', 'spine', 'hips'),
    }.items()
}

PREPARE = """async ({action, motionURL, bindings, measureOnly}) => {
  const player = reviewPlayer;
  const avatar = player.active.vrm;
  const fit = player.active.handContact;
  if (!fit && !measureOnly) throw new Error('The offline worker has no contact solver for this model');
  const response = await fetch(motionURL);
  if (!response.ok) throw new Error('Could not read the frozen animation for its bind-space basis');
  const original = await player.loader.parseAsync(await response.arrayBuffer(), new URL('.', response.url).href);
  original.scene.updateMatrixWorld(true);
  const nodes = Object.fromEntries(bindings.map(({bone}) => [bone, avatar.humanoid.getNormalizedBoneNode(bone)]));
  const source = await Promise.all(bindings.map(async ({bone, node, parent}) => {
    const target = nodes[bone];
    if (!target) throw new Error(`The model has no normalized ${bone}`);
    const sourceNode = await original.parser.getDependency('node', node);
    const sourceParent = await original.parser.getDependency('node', parent);
    const sourceBasis = sourceNode.getWorldQuaternion(target.quaternion.clone());
    const inverseParent = sourceParent.getWorldQuaternion(target.quaternion.clone()).invert();
    return {bone, target, sourceBasis, inverseParent, previous:null};
  }));
  const chains = ['left','right'].flatMap(side => {
    const bones = ['UpperArm','LowerArm','Hand'].map(joint => avatar.humanoid.getNormalizedBoneNode(side+joint));
    return bones.every(Boolean) ? [bones] : [];
  });
  const snapshot = () => chains.map(([upper, lower, hand]) => {
    const p = upper.position.clone();
    const arm = upper.getWorldPosition(p.clone()).distanceTo(lower.getWorldPosition(p.clone()));
    const forearm = lower.getWorldPosition(p.clone()).distanceTo(hand.getWorldPosition(p.clone()));
    return {
      arm, forearm, wrist: hand.getWorldPosition(p).toArray(),
      rotation: hand.getWorldQuaternion(hand.quaternion.clone()).normalize(),
    };
  });
  const stats = {lengthDriftMeters:0, wristAngleRadians:0, maxWristShiftMeters:0, adjustedSamples:0,
    closedBodyGroups:fit?.closedGroups ?? [],
    changes:Object.fromEntries(bindings.map(({bone})=>[bone,0]))};
  const apply = fit?.apply;
  if (measureOnly && fit) fit.apply = () => {};
  else if (apply) fit.apply = () => {
    avatar.scene.updateMatrixWorld(true);
    const original = snapshot();
    const before = source.map(entry => entry.target.quaternion.clone().normalize());
    apply.call(fit);
    avatar.scene.updateMatrixWorld(true);
    const revised = snapshot();
    let adjusted = false;
    source.forEach((entry,index) => {
      if (before[index].angleTo(entry.target.quaternion.clone().normalize()) > 1e-5) {
        stats.changes[entry.bone]++;
        adjusted = true;
      }
    });
    if (adjusted) stats.adjustedSamples++;
    original.forEach((prior,index) => {
      const current = revised[index];
      stats.lengthDriftMeters = Math.max(stats.lengthDriftMeters,
        Math.abs(prior.arm-current.arm), Math.abs(prior.forearm-current.forearm));
      stats.wristAngleRadians = Math.max(stats.wristAngleRadians, prior.rotation.angleTo(current.rotation));
      stats.maxWristShiftMeters = Math.max(stats.maxWristShiftMeters,
        Math.hypot(...prior.wrist.map((value,i)=>value-current.wrist[i])));
    });
  };
  // The pose is advanced with the ordinary fixed clock, without paying for frames that
  // this authoring step does not capture or deliver.
  player.renderer.render = () => {};
  await player.play(action);
  window.motionFit = {source, stats, last:0, wrists:['left','right'].map(side=>avatar.humanoid.getNormalizedBoneNode(side+'Hand')),
    fingertips:['left','right'].map(side=>avatar.humanoid.getRawBoneNode(side+'MiddleDistal'))};
  const sourceTimes = [...new Set(original.animations[0].tracks.flatMap(track => Array.from(track.times)))];
  return {...player.snapshot(), sourceTimes};
}"""

SAMPLE = """({times}) => {
  const player = reviewPlayer;
  const {source, stats, wrists, fingertips} = motionFit;
  const flip = player.active.vrm.meta.metaVersion === '0';
  const positions=[], palms=[], local=[];
  const values = times.map(time => {
    if (time > motionFit.last) player.step(time - motionFit.last);
    motionFit.last = time;
    if (Math.abs(player.snapshot().time - time) > 1e-6) throw new Error('The bake skipped a source time');
    player.scene.updateMatrixWorld(true);
    const wristsNow = wrists.map(wrist => wrist?.getWorldPosition(wrist.position.clone()));
    positions.push(wristsNow.map(wrist=>wrist?.toArray() ?? [0,0,0]));
    palms.push(wristsNow.map((wrist,i)=>{
      const modeled = player.active.handContact?.palm(i === 0 ? 'left' : 'right');
      if (modeled) return modeled;
      const tip = fingertips[i]?.getWorldPosition(fingertips[i].position.clone());
      return wrist ? (tip ? wrist.clone().lerp(tip,.5) : wrist).toArray() : [0,0,0];
    }));
    local.push(source.map(entry=>entry.target.quaternion.clone().normalize().toArray()));
    return source.map(entry => {
      const q = entry.target.quaternion.clone().normalize();
      if (flip) { q.x = -q.x; q.z = -q.z; }
      q.premultiply(entry.inverseParent).multiply(entry.sourceBasis).normalize();
      if (entry.previous && q.dot(entry.previous) < 0) q.set(-q.x,-q.y,-q.z,-q.w);
      entry.previous = q;
      return q.toArray();
    });
  });
  return {values, positions, palms, local, stats, clock:player.snapshot()};
}"""


def _bindings(doc):
    human = doc['extensions']['VRMC_vrm_animation']['humanoid']['humanBones']
    animation = doc['animations'][0]
    active = {channel['target'].get('node'): index for index, channel in enumerate(animation['channels'])
              if channel['target'].get('path') == 'rotation'}
    result = []
    supported = set()
    for side in ('left', 'right'):
        chain = {bone for bone in BONES if bone.startswith(side)}
        if chain.issubset(human) and any(human[bone]['node'] in active for bone in chain):
            supported.update(chain)
    for bone in BONES:
        if bone not in supported:
            continue
        target = human[bone]['node']
        parent = next((human[name]['node'] for name in PARENT_BONES[bone] if name in human), None)
        if parent is None:
            raise ValueError(f'VRMA has no humanoid parent bind pose for {bone}')
        result.append({'bone': bone, 'node': target, 'channel': active.get(target), 'parent': parent})
    return result


def _times(duration, source_times):
    if duration <= 0:
        raise ValueError('The source motion has no duration')
    times = [struct.unpack('<f', struct.pack('<f', i / RATE))[0]
             for i in range(int(duration * RATE) + 1)]
    authored = sorted({t for t in source_times if 0 <= t <= duration} | {0., duration})
    nominal = [t for t in times if t < duration] + [duration]
    # Keep the source key when it almost coincides with a regular sample. Adjacent
    # sub-millisecond poses turn a wrist speed limit into a discontinuous choice.
    grid = []
    for time in nominal:
        index = bisect_left(authored,time)
        if all(abs(key-time) > .25/RATE for key in authored[max(0,index-1):index+1]):
            grid.append(time)
    return sorted(set(grid) | set(authored)), len(nominal), len(authored)


def _bake(worker, outfit, action, bindings, expected_motion, expected_model):
    with _review_page(worker) as page:
        page.connection.settimeout(600)
        model = page.evaluate(OPEN_PLAYER, outfit)
        if model['modelSha256'] != expected_model:
            raise ValueError('The offline worker loaded a different model')
        started = page.evaluate(PREPARE, {'action': action, 'motionURL': '/'+expected_motion['url'], 'bindings': bindings})
        if started['motionSha256'] != expected_motion['sha256']:
            raise ValueError('The offline worker loaded a different motion')
        times, regular_count, authored_count = _times(started['duration'], started['sourceTimes'])
        values = []
        for start in range(0, len(times), AUTHORING_BATCH):
            sample = page.evaluate(SAMPLE, {'times': times[start:start+AUTHORING_BATCH]})
            values.extend(sample['values'])
        clock = sample['clock']
        if clock['lastCompletedTime'] != started['duration'] or clock['lastCompletedActionId'] != action:
            raise ValueError('The offline worker did not reach the original final rendered pose')
        return times, values, sample['stats'], clock, regular_count, authored_count


MAX_CORRECTION_SPEED = 0.36  # meters per second on the rig, not the original wrist path
MIN_CORRECTION_SQUARED = 1e-10


def _difference(a, b):
    return tuple(i-j for i, j in zip(a, b, strict=True))


def _squared(vector):
    return sum(v*v for v in vector)


def _screen_speeds(velocity):
    x,y,z = velocity
    return (math.hypot(x,y),math.hypot((x-z)/math.sqrt(2),y),math.hypot(z,y),math.hypot((x+z)/math.sqrt(2),y))


def _continuity_path(times, candidates, mandatory=None, source_positions=None, desktop_scale=0., rejected=None):
    """Select collision-checked poses with a cost on wrist speed and acceleration."""
    previous = {(0, 0): 0.0}
    speeds = {(0, 0):(0.,0.,0.)}
    predecessors = []
    for i in range(1, len(times)):
        dt = times[i]-times[i-1]
        if mandatory and i in mandatory:
            choices = mandatory[i]
        else:
            choices = (0,) if i == len(times)-1 else range(len(candidates[i]))
        base = tuple(value/dt for value in _difference(source_positions[i],source_positions[i-1])) if source_positions else None
        original_screen = _screen_speeds(base) if base else None
        next_costs, next_speeds = {}, {}
        back = {}
        edges = {}
        for _,prior in previous:
            if prior in edges:
                continue
            prior_offset = candidates[i-1][prior][0]
            valid = []
            for current in choices:
                if rejected and (i,prior,current) in rejected:
                    continue
                offset, benefit, _ = candidates[i][current]
                speed = tuple(v/dt for v in _difference(offset,prior_offset))
                length = _squared(speed)
                if length > MAX_CORRECTION_SPEED**2 + 1e-10:
                    if not original_screen or desktop_scale <= 0:
                        continue
                    posed = _screen_speeds(tuple(u+v for u,v in zip(base,speed,strict=True)))
                    extra = max(_difference(posed,original_screen)) * desktop_scale/RATE
                    if extra > 1:
                        continue
                valid.append((current,speed,.6*length-benefit))
            edges[prior] = valid
        for (older, prior), accrued in previous.items():
            for current,speed,penalty in edges[prior]:
                if i > 1:
                    penalty += .32 * _squared(_difference(speed, speeds[(older,prior)]))
                score = accrued + dt*penalty
                key = (prior, current)
                if score < next_costs.get(key, math.inf):
                    next_costs[key] = score
                    next_speeds[key] = speed
                    back[key] = (older, prior)
        previous = next_costs
        speeds = next_speeds
        predecessors.append(back)
        if not previous:
            return None
    key = min(previous, key=previous.get)
    picked = [key[1]]
    for back in reversed(predecessors):
        key = back[key]
        picked.append(key[1])
    return list(reversed(picked))


BRIDGES = """({times, targets}) => {
  const player = reviewPlayer;
  const fitter = player.active.handContact;
  if (!fitter?.bridge) return [];
  const flip = player.active.vrm.meta.metaVersion === '0';
  return times.map((time, index) => {
    if (time > motionFit.last) player.step(time - motionFit.last);
    motionFit.last = time;
    return targets[index].map((options, sideIndex) => {
      if (!options.length) return [];
      const side = sideIndex === 0 ? 'left' : 'right';
      const bones = motionFit.source.filter(entry => entry.bone.startsWith(side));
      const measured = fitter.bridges(side, options.map(({route, relativeRotations, ...target}) => {
        if (!relativeRotations) return target;
        const rotations = relativeRotations.map((value,i)=>{
          const q = bones[i].target.quaternion.clone();
          return q.multiply(q.clone().fromArray(value)).toArray();
        });
        return {...target, rotations};
      }));
      return options.flatMap(({route}, i) => {
        return (measured[i] ?? []).map(option => {
          const values = option.rotations.map((values, i) => {
            const {target, inverseParent, sourceBasis} = bones[i];
            const q = target.quaternion.clone().fromArray(values);
            if (flip) { q.x = -q.x; q.z = -q.z; }
            return q.premultiply(inverseParent).multiply(sourceBasis).normalize().toArray();
          });
          return {offset:option.offset, palmOffset:option.palmOffset, improvement:option.improvement, depth:option.depth,
            sourceDepth:option.sourceDepth, crossings:option.crossings, sourceCrossings:option.sourceCrossings,
            trunk:option.trunk, sourceTrunk:option.sourceTrunk,
            constraint:option.constraint, crossingGroups:option.crossingGroups,
            sourceGroups:option.sourceGroups, growthGroups:option.growthGroups, route, values};
        });
      });
    });
  });
}"""


TRANSITIONS = """checks => {
  const player = reviewPlayer, fitter = player.active.handContact;
  const flip = player.active.vrm.meta.metaVersion === '0';
  return checks.map(({i,time,u,from,to,written}) => {
    if (time > motionFit.last) player.step(time - motionFit.last);
    motionFit.last = time;
    const saved = motionFit.source.map(({target}) => target.quaternion.clone());
    const contacts = fitter.inspectTransition(() => {
      motionFit.source.forEach(({target,inverseParent,sourceBasis},j) => {
        if (!written[j]) return;
        const q = saved[j].clone().fromArray(from[j]).slerp(saved[j].clone().fromArray(to[j]),u);
        q.premultiply(inverseParent.clone().invert()).multiply(sourceBasis.clone().invert());
        if (flip) { q.x = -q.x; q.z = -q.z; }
        target.quaternion.copy(q.normalize());
      });
    });
    motionFit.source.forEach(({target},j) => target.quaternion.copy(saved[j]));
    player.active.vrm.humanoid.update();
    player.scene.updateMatrixWorld(true);
    return {i,time,contacts};
  });
}"""


def _relative_rotation(original, revised):
    ax,ay,az,aw = -original[0],-original[1],-original[2],original[3]
    bx,by,bz,bw = revised
    return (aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx,
            aw*bz+ax*by-ay*bx+az*bw, aw*bw-ax*bx-ay*by-az*bz)


def _hand_rotation(first, second, indices):
    if len(indices) != 3:
        return 0.
    j = indices[-1]
    return 2*math.acos(min(1.,abs(sum(a*b for a,b in zip(first[j],second[j],strict=True)))))


def _bridge_targets(i, times, corrections, palm_corrections, original, revised, side_indices, influence, spans):
    targets = []
    for side, indices in enumerate(side_indices):
        options = []
        targets.append(options)
        if len(indices) != 3:
            continue
        offsets = corrections[side]
        span = spans[side]
        first = bisect_left(times, times[i] - span)
        last = bisect_right(times, times[i] + span)
        neighbors = [j for j in range(first,last) if influence[side][j] and
                     abs(times[j]-times[i]) <= influence[side][j]]
        directions = []
        strongest = max(neighbors, key=lambda j:influence[side][j], default=i)
        order = sorted(neighbors, key=lambda j:(j != i, j != strongest, abs(times[j]-times[i])))
        for neighbor in order:
            translation = offsets[neighbor]
            angle_only = _squared(translation)<=MIN_CORRECTION_SQUARED
            offset = palm_corrections[side][neighbor] if angle_only else translation
            # Keep stronger offsets in the same direction so a route can begin in time.
            if any(sum(a*b for a,b in zip(offset,chosen,strict=True)) >
                   .80 * math.sqrt(_squared(offset)*_squared(chosen)) and
                   _squared(offset) < 1.5*_squared(chosen) for chosen in directions):
                continue
            if neighbor == i:
                options.append({'rotations': [revised[i][j] for j in indices]})
            else:
                u = abs(times[neighbor]-times[i]) / influence[side][neighbor]
                target = {'relativeRotations':[_relative_rotation(original[neighbor][j],revised[neighbor][j]) for j in indices]} \
                    if angle_only else {'offset':offset}
                options.append({**target, 'ramp':1 - u*u*(3-2*u)})
            directions.append(offset)
            if len(options) == 3:
                break
        if directions:
            # Provide both depth routes when all shortest contact solves chose the same side.
            depth = 1.55 * max(math.sqrt(_squared(offset)) for offset in directions)
            options.extend(({'surfaceDepth':-depth},{'surfaceDepth':depth},
                            {'surfaceDepth':depth,'lateral':-.65},{'surfaceDepth':depth,'lateral':.65}))
    return targets


def _measure_targets(page, source_url, outfit, bindings, times, targets):
    _replay(page, source_url, outfit, 'original', bindings, [0.])
    measured = []
    for start in range(0,len(times),AUTHORING_BATCH):
        stop = start+AUTHORING_BATCH
        measured.extend(page.evaluate(BRIDGES, {'times':times[start:stop], 'targets':targets[start:stop]}))
    return measured


def _clearance_routes(times, corrections, side_indices, height):
    routes = []
    for side, indices in enumerate(side_indices):
        if len(indices) != 3:
            continue
        offsets = corrections[side]
        contacts = [i for i,offset in enumerate(offsets) if _squared(offset)>(.004*height)**2]
        groups = []
        for i in contacts:
            if not groups or times[i]-times[groups[-1][-1]] > .075:
                groups.append([])
            groups[-1].append(i)
        for group in groups:
            strongest = max(group,key=lambda i:_squared(offsets[i]))
            peak = math.sqrt(_squared(offsets[strongest]))
            if peak < .03*height:
                continue
            extent = min(.065*height, peak*1.22)
            directions = []
            for i in sorted(group,key=lambda i:-_squared(offsets[i])):
                length = math.sqrt(_squared(offsets[i]))
                if length < .67*peak:
                    break
                direction = tuple(value/length for value in offsets[i])
                if all(sum(a*b for a,b in zip(direction,prior,strict=True)) < .92 for prior in directions):
                    directions.append(direction)
                if len(directions) == 2:
                    break
            for direction in directions:
                first_contact, last_contact = group[0], group[-1]
                margin = extent/MAX_CORRECTION_SPEED + .03
                routes.append((side,direction,extent,
                               bisect_left(times,times[first_contact]-.05),bisect_right(times,times[last_contact]+.05),
                               bisect_left(times,times[first_contact]-margin),bisect_right(times,times[last_contact]+margin)))
    return routes


def _route_envelopes(times, routes, measured, tolerance):
    targets = [[[],[]] for _ in times]
    for route,(side,direction,_,contact_start,contact_stop,first,last) in enumerate(routes):
        samples = [0.] * (last-first)
        for i in range(contact_start,contact_stop):
            route_poses = [row for row in measured[i][side] if row.get('route')==route and row['sourceDepth'] > tolerance]
            choices = [row for row in route_poses if row['depth']<=tolerance and row['crossings']==0]
            if not choices and route_poses:
                lowest_depth = min(row['depth'] for row in route_poses)
                choices = [row for row in route_poses if row['depth']<=lowest_depth+tolerance/2 and
                           row['depth'] < .90*row['sourceDepth']]
            if choices:
                samples[i-first] = min(sum(a*b for a,b in zip(row['offset'],direction,strict=True)) for row in choices)
        for i in range(1,len(samples)):
            samples[i] = max(samples[i],samples[i-1] - .93*MAX_CORRECTION_SPEED*(times[first+i]-times[first+i-1]))
        for i in range(len(samples)-2,-1,-1):
            samples[i] = max(samples[i],samples[i+1] - .93*MAX_CORRECTION_SPEED*(times[first+i+1]-times[first+i]))
        for i,depth in enumerate(samples,first):
            if depth>0:
                targets[i][side].append({'route':route,'offset':[depth*value for value in direction],'exact':True})
    return targets


def _hard_anchor_plans(times, measured, side_indices, height):
    plans = []
    for side, indices in enumerate(side_indices):
        if len(indices) != 3:
            continue
        contacts = []
        for i,row in enumerate(measured):
            poses = [pose for pose in row[side] if pose['depth']<=.001*height and
                     (pose['sourceDepth']>.003*height or (pose['sourceTrunk']>0 and pose['trunk']==0))]
            if not poses:
                continue
            if not contacts or times[i]-times[contacts[-1][-1][0]]>.075:
                contacts.append([])
            contacts[-1].append((i,poses))
        for contact in contacts:
            if not any(pose['sourceDepth']>=.006*height or pose['sourceTrunk']>0 for _,poses in contact for pose in poses):
                continue
            knots = []
            for i,poses in contact:
                prior = knots[-1][1] if knots else (0.,0.,0.)
                target = min(poses,key=lambda pose:_squared(_difference(pose['offset'],prior)))
                knots.append((times[i],target['offset']))
            approach = .04 + 1.5*math.sqrt(_squared(knots[0][1])) / MAX_CORRECTION_SPEED
            release = .04 + 1.5*math.sqrt(_squared(knots[-1][1])) / MAX_CORRECTION_SPEED
            knots.insert(0,(max(times[0],knots[0][0]-approach),(0.,0.,0.)))
            knots.append((min(times[-1],knots[-1][0]+release),(0.,0.,0.)))
            start,stop = bisect_right(times,knots[0][0]),bisect_left(times,knots[-1][0])
            plan = {}
            marks = [time for time,_ in knots]
            for i in range(start,stop):
                j = bisect_right(marks,times[i])-1
                begin,before = knots[j]
                end,after = knots[j+1]
                u = (times[i]-begin)/(end-begin)
                if j in (0,len(knots)-2):
                    u = u*u*(3-2*u)
                plan[i] = tuple(a + (b-a)*u for a,b in zip(before,after,strict=True))
            if plan:
                plans.append((side,contact[0][0],plan))
    return plans


def _measure_anchor_plans(page, source_url, outfit, bindings, times, plans):
    targets = [[[],[]] for _ in times]
    for route,(side,_,plan) in enumerate(plans):
        for i,offset in plan.items():
            targets[i][side].append({'route':route,'offset':offset,'exact':True,'inspect':True})
    measured = _measure_targets(page,source_url,outfit,bindings,times,targets)
    return [{i:next((pose for pose in measured[i][side] if pose.get('route')==route),None) for i in plan}
            for route,(side,_,plan) in enumerate(plans)]


def _delay_anchor_plans(page, source_url, outfit, bindings, times, plans, measured, height):
    options = [[[],[]] for _ in times]
    releases = {}
    for route,((side,onset,plan),poses) in enumerate(zip(plans,measured,strict=True)):
        blocked = {i:pose for i,pose in poses.items() if i<onset and pose is not None and pose['constraint']}
        growth = {group for pose in blocked.values() for group in pose['growthGroups']}
        previous = [i for i,pose in poses.items() if i<onset and pose is not None and growth.intersection(pose['sourceGroups'])]
        if not blocked:
            continue
        if previous:
            first = max(previous)+1
            mode = 'after prior contact'
        elif any(pose['crossingGroups'] and not pose['growthGroups'] for pose in blocked.values()):
            # Give a path around an open surface more room before the blocked edge.
            approach = math.sqrt(_squared(plan[onset]))/MAX_CORRECTION_SPEED
            first = bisect_left(times,times[min(plan)]-approach)
            mode = 'earlier lateral approach'
        else:
            continue
        if first>=onset:
            continue
        releases[route] = (first,sorted(growth),mode)
        early = [i for i in blocked if first<i<onset and blocked[i]['crossingGroups']]
        if not early:
            continue
        ranked = sorted(early,key=lambda i:-sum(group['count'] for group in blocked[i]['crossingGroups']))
        marks = sorted({early[0],early[-1],*ranked[:3]})
        for i in marks:
            for k in range(8):
                yaw = k*math.pi/4
                direction = (math.cos(yaw),0.,math.sin(yaw))
                for amplitude in (.012*height,.020*height):
                    offset = [value+amplitude*d for value,d in zip(plan[i],direction,strict=True)]
                    options[i][side].append({'route':route,'offset':offset,'exact':True})
    if not releases:
        return [],[]
    tested = _measure_targets(page,source_url,outfit,bindings,times,options)
    alternatives, evidence = [],[]
    for route,(first,groups,mode) in releases.items():
        side,onset,plan = plans[route]
        marks = [(first,(0.,0.,0.))]
        for i in range(first+1,onset):
            choices = [pose for pose in tested[i][side] if pose.get('route')==route and pose['depth']<=.001*height]
            if choices:
                pose=min(choices,key=lambda row:_squared(_difference(row['offset'],marks[-1][1])))
                marks.append((i,pose['offset']))
        marks.append((onset,plan[onset]))
        offsets = {i:offset for i,offset in plan.items() if i>=onset}
        for (a,left),(b,right) in zip(marks[:-1],marks[1:],strict=True):
            for i in range(a,b):
                ratio=(times[i]-times[a])/(times[b]-times[a])
                offsets[i]=tuple(u+(v-u)*ratio for u,v in zip(left,right,strict=True))
        alternatives.append((side,onset,dict(sorted(offsets.items()))))
        evidence.append({'mode':mode,'releasedGroups':groups,'departureSeconds':times[first],'firstAnchorSeconds':times[onset],
                         'verifiedWaypoints':len(marks)-2})
    return alternatives,evidence


def _refine_anchor_plans(times, plans, measured, height):
    refined = []
    for (side,onset,plan),poses in zip(plans,measured,strict=True):
        updated = dict(plan)
        peaks = []
        for i,pose in sorted(poses.items(),key=lambda item:-(item[1]['depth'] if item[1] else 0)):
            if pose is None or pose['depth']<=.001*height:
                break
            if pose['constraint']:
                continue
            if all(abs(times[i]-times[j])>.085 for j in peaks):
                peaks.append(i)
                length = math.sqrt(_squared(plan[i]))
                if length<=.001*height:
                    continue
                boost = tuple(value*(pose['depth']+.001*height)/length for value in plan[i])
                for j in updated:
                    u = max(0.,1-abs(times[j]-times[i])/.12)
                    if u:
                        updated[j] = tuple(value+delta*u*u*(3-2*u) for value,delta in zip(updated[j],boost,strict=True))
        refined.append((side,onset,updated))
    return refined

def _replay(page, worker, outfit, action, bindings, times=None):
    page.evaluate('() => globalThis.reviewPlayer?.dispose()')
    page.evaluate(OPEN_PLAYER, outfit)
    state = page.evaluate(PREPARE, {'action': action, 'motionURL': worker, 'bindings': bindings, 'measureOnly': True})
    regular_count = 0
    if times is None:
        if not state['sourceTimes']:
            raise ValueError('The source animation has no readable key times')
        times, regular_count, _ = _times(state['duration'], state['sourceTimes'])
    values, positions, local, palms = [], [], [], []
    for start in range(0, len(times), 120):
        sample = page.evaluate(SAMPLE, {'times': times[start:start+120]})
        values.extend(sample['values'])
        positions.extend(sample['positions'])
        local.extend(sample['local'])
        palms.extend(sample['palms'])
    return times, values, positions, local, sample['clock'], regular_count, len(state['sourceTimes']), palms


def _path_candidates(times, original, corrections, side_indices, bridges, plans, anchors, height, source_palms, scale):
    all_rows, all_mandatory = [], []
    selected_plans = 0
    for side, indices in enumerate(side_indices):
        rows = []
        for i, offset in enumerate(corrections[side]):
            raw = [original[i][j] for j in indices]
            options = [((0.,0.,0.),0.,raw)]
            if bridges:
                options.extend((option['palmOffset'],option['improvement'],option['values']) for option in bridges[i][side])
            rows.append(options)
        mandatory = {}
        for (plan_side,_,_),poses in zip(plans,anchors,strict=True):
            if side != plan_side:
                continue
            claims = {}
            for i,pose in poses.items():
                if pose is not None and not pose['constraint']:
                    claims[i] = (len(rows[i]),)
                    rows[i].append((pose['palmOffset'],pose['improvement'],pose['values']))
            clear_path = len(claims) == len(poses) and all(pose['depth']<=.001*height and pose['trunk']<=pose['sourceTrunk']
                                                         for pose in poses.values())
            if clear_path and not claims.keys() & mandatory.keys() and _continuity_path(times,rows,mandatory|claims,source_palms[side],scale):
                mandatory.update(claims)
                selected_plans += 1
        all_rows.append(rows)
        all_mandatory.append(mandatory)
    return all_rows, all_mandatory, selected_plans


def _validated_paths(page, source_url, outfit, bindings, times, original, side_indices,
                     candidates, mandatory, source_palms, scale, nonlinear=()):
    rejected = [set(),set()]
    verified = set()
    failures = []
    preserved = set()
    checked = 0
    pass_index = 0
    available = page.evaluate("() => Boolean(reviewPlayer.active.handContact?.inspectTransition)")
    if not available and any(len(row)>1 for side in candidates for row in side):
        raise ValueError('The offline worker needs transition inspection support')

    def find(side):
        args = (times,candidates[side],mandatory[side],source_palms[side],scale,rejected[side])
        path = _continuity_path(*args)
        if path is None:
            mandatory[side].clear()
            path = _continuity_path(*args)
        return path

    while True:
        chosen = [find(side) for side in range(2)]
        paths = [[row[index] for row,index in zip(rows,path,strict=True)]
                 for rows,path in zip(candidates,chosen,strict=True)]
        poses = [list(row) for row in original]
        for indices,path in zip(side_indices,paths,strict=True):
            for row,(_,_,values) in zip(poses,path,strict=True):
                for j,rotation in zip(indices,values,strict=True):
                    row[j] = rotation
        written = tuple(any(not _same_rotation(row[j],base[j]) for row,base in zip(poses,original,strict=True))
                        for j in range(len(bindings)))
        resampled = {side for side,indices in enumerate(side_indices) if any(written[j] and j in nonlinear for j in indices)}
        edges = {}
        requests = []
        for i,(start,end) in enumerate(zip(times[:-1],times[1:],strict=True),1):
            left = (chosen[0][i-1],chosen[0][i])
            right = (chosen[1][i-1],chosen[1][i])
            key = (i,left,right,written)
            if (not any(left+right) and not resampled) or key in verified:
                continue
            edges[i] = key
            for fraction in (.25,.5,.75):
                requests.append({'i':i,'time':start+(end-start)*fraction,'u':fraction,
                                 'from':poses[i-1],'to':poses[i],'written':written})
        if not requests:
            return paths, {'samplesChecked':checked,'regressions':failures,'preservedSourceInterpolation':sorted(preserved)}
        _replay(page,source_url,outfit,'original',bindings,[0.])
        blocked = {}
        for start in range(0,len(requests),AUTHORING_BATCH):
            for sample in page.evaluate(TRANSITIONS,requests[start:start+AUTHORING_BATCH]):
                checked += 1
                if sample['contacts']:
                    blocked[sample['i']] = edges[sample['i']]
                    failures.append(sample)
        verified.update(key for i,key in edges.items() if i not in blocked)
        if not blocked:
            return paths, {'samplesChecked':checked,'regressions':failures,'preservedSourceInterpolation':sorted(preserved)}
        pass_index += 1
        for i,left,right,_ in blocked.values():
            choices = (left,right)
            if not any(left+right):
                for side in resampled:
                    preserved.update(bindings[j]['bone'] for j in side_indices[side] if written[j])
                    candidates[side] = [row[:1] for row in candidates[side]]
                    mandatory[side].clear()
            for side,(prior,current) in enumerate(choices):
                if not (prior or current):
                    continue
                if pass_index < 3:
                    rejected[side].add((i,prior,current))
                    for endpoint in (i-1,i):
                        mandatory[side].pop(endpoint,None)
                    continue
                # Keep the original curve through an unresolved section. Lock the
                # connected run so dropping an isolated key cannot make a new jump.
                first,last = i-1,i
                while first>0 and chosen[side][first-1]:
                    first -= 1
                while last+1<len(times) and chosen[side][last+1]:
                    last += 1
                for j in range(first,last+1):
                    candidates[side][j] = candidates[side][j][:1]
                    mandatory[side].pop(j,None)


def _same_rotation(left, right):
    return abs(sum(a*b for a,b in zip(left,right,strict=True))) >= 1-1e-10


def _stabilize(base, model, motion, first_pass, outfit, bindings, temp, dist):
    """Choose a continuous trajectory from source and already-tested fit samples."""
    working = Path(temp)/'replay'
    frozen = build(
        working, [(outfit, base/model['url'])],
        [('original', 'Source', base/motion['url']), ('candidate', 'First fit', first_pass)], dist,
    )
    worker, manifest = verify(working, frozen['revision'])
    source_url = '/'+manifest['actions']['original']['motion']['url']
    animation = parse_glb(base/motion['url'],'VRMC_vrm_animation')['animations'][0]
    nonlinear = {j for j,item in enumerate(bindings) if item['channel'] is not None and
                 animation['samplers'][animation['channels'][item['channel']]['sampler']].get('interpolation','LINEAR') != 'LINEAR'}
    with _review_page(worker) as page:
        page.connection.settimeout(600)
        times, original, neutral, initial_local, _, regular_count, authored_count, initial_palms = _replay(page, source_url, outfit, 'original', bindings)
        _, revised, positions, fitted_local, clock, _, _, fitted_palms = _replay(page, source_url, outfit, 'candidate', bindings, times)
        corrections = [[_difference(p[i], q[i]) for p,q in zip(positions, neutral, strict=True)] for i in range(2)]
        palm_corrections = [[_difference(p[i],q[i]) for p,q in zip(fitted_palms,initial_palms,strict=True)] for i in range(2)]
        source_palms = [[pose[side] for pose in initial_palms] for side in range(2)]
        side_indices = [[j for j,item in enumerate(bindings) if item['bone'].startswith(side)] for side in ('left','right')]
        closed_groups = page.evaluate("() => reviewPlayer.active.handContact?.closedGroups ?? []")
        scale = page.evaluate("() => 168/(reviewPlayer.camera.top-reviewPlayer.camera.bottom)")
        bridges = []
        route_count = 0
        envelope_count = 0
        plans, anchors = [], []
        departures = []
        if page.evaluate("() => Boolean(reviewPlayer.active.handContact?.bridge)"):
            influence = []
            for wrists,palms,indices in zip(corrections,palm_corrections,side_indices,strict=True):
                distances = [max(math.sqrt(_squared(wrist)),math.sqrt(_squared(palm)),.022*_hand_rotation(a,b,indices))
                             for wrist,palm,a,b in zip(wrists,palms,initial_local,fitted_local,strict=True)]
                influence.append([.055 + 1.5*d/MAX_CORRECTION_SPEED if d*d>MIN_CORRECTION_SQUARED else 0 for d in distances])
            spans = [max(side) for side in influence]
            targets = [_bridge_targets(i,times,corrections,palm_corrections,initial_local,fitted_local,side_indices,influence,spans)
                       for i in range(len(times))]
            height = page.evaluate("() => reviewPlayer.active.bounds.max.y-reviewPlayer.active.bounds.min.y")
            routes = _clearance_routes(times,corrections,side_indices,height) if closed_groups else []
            route_count = len(routes)
            for route,(side,direction,extent,first,last,_,_) in enumerate(routes):
                for i in range(first,last):
                    targets[i][side].append({'route':route,'offset':[extent*value for value in direction]})
            bridges = _measure_targets(page,source_url,outfit,bindings,times,targets)
            if routes:
                envelopes = _route_envelopes(times,routes,bridges,.001*height)
                if any(left or right for left,right in envelopes):
                    tested = _measure_targets(page,source_url,outfit,bindings,times,envelopes)
                    for row,checked in zip(bridges,tested,strict=True):
                        for options,candidates in zip(row,checked,strict=True):
                            options.extend(candidates)
                            envelope_count += len(candidates)
            plans = _hard_anchor_plans(times,bridges,side_indices,height) if bridges else []
            if plans:
                anchors = _measure_anchor_plans(page,source_url,outfit,bindings,times,plans)
                delayed,departures = _delay_anchor_plans(page,source_url,outfit,bindings,times,plans,anchors,height)
                if delayed:
                    plans.extend(delayed)
                    anchors.extend(_measure_anchor_plans(page,source_url,outfit,bindings,times,delayed))
                refined = _refine_anchor_plans(times,plans,anchors,height)
                if refined != plans:
                    retested = _measure_anchor_plans(page,source_url,outfit,bindings,times,refined)
                    for i,(prior,revision) in enumerate(zip(anchors,retested,strict=True)):
                        original_poses = [(k,pose['depth']) for k,pose in prior.items() if pose is not None and not pose['constraint']]
                        safe = all(revision[k] is not None and not revision[k]['constraint'] and
                                   revision[k]['depth']<=depth+.00025*height for k,depth in original_poses)
                        if safe and sum(revision[k]['depth']-depth for k,depth in original_poses)<0:
                            anchors[i] = revision

        candidates, mandatory, selected_plans = _path_candidates(
            times, original, corrections, side_indices, bridges, plans, anchors,
            height if bridges else 0., source_palms, scale,
        )
        paths, transition_stats = _validated_paths(
            page, source_url, outfit, bindings, times, original, side_indices,
            candidates, mandatory, source_palms, scale, nonlinear,
        )

    result = [list(row) for row in original]
    changes = {entry['bone']:0 for entry in bindings}
    for side, indices in enumerate(side_indices):
        for i, (_, _, rotations) in enumerate(paths[side]):
            for j,rotation in zip(indices,rotations,strict=True):
                if not _same_rotation(original[i][j],rotation):
                    changes[bindings[j]['bone']]+=1
                result[i][j]=rotation
    stats = {
        'changes':changes,
        'transitions':transition_stats,
        'nominalCorrectionSpeedMetersPerSecond':MAX_CORRECTION_SPEED,
        'maxCorrectionSpeedMetersPerSecond':max(math.sqrt(_squared(_difference(b[0],a[0]))) / (t1-t0)
            for path in paths for a,b,t0,t1 in zip(path[:-1],path[1:],times[:-1],times[1:],strict=True)),
        'closedBodyGroups':closed_groups,
        'testedClearanceDirections':route_count,
        'acceptedEnvelopeSamples':envelope_count,
        'testedHardAnchorPlans':len(plans), 'selectedHardAnchorPlans':selected_plans,
        'delayedDepartures':departures,
        'hardAnchorConstraints':[[{'time':times[i],'reason':pose['constraint'] if pose else 'arm reach',
                                   'groups':(pose['growthGroups']+[group['name'] for group in pose['crossingGroups']]) if pose else []}
                                  for i,pose in path.items() if pose is None or pose['constraint']] for path in anchors],
        'retainedWristSamples':[sum(_squared(offset)>MIN_CORRECTION_SQUARED for offset,_,_ in path) for path in paths],
        'proposedWristSamples':[sum(_squared(offset)>MIN_CORRECTION_SQUARED for offset in side) for side in corrections],
        'contactCheckedIntermediateSamples':sum(len(side) for row in bridges for side in row),
    }
    return times, result, stats, clock, regular_count, authored_count

def _append_accessor(doc, binary, values, shape, bounds=None):
    blob = struct.pack(f'<{len(values)}f', *values)
    view = len(doc['bufferViews'])
    doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(blob)})
    binary.extend(blob)
    accessor = dict(bufferView=view, componentType=5126, count=len(values)//(4 if shape == 'VEC4' else 1), type=shape)
    if bounds is not None:
        accessor.update(min=[bounds[0]], max=[bounds[1]])
    doc['accessors'].append(accessor)
    return len(doc['accessors'])-1


def _write_motion(source, doc, output, times, values, bindings, stats, model_sha, source_sha):
    payload = Path(native(source)).read_bytes()
    json_size, = struct.unpack_from('<I', payload, 12)
    bin_start = 28 + json_size
    length, tag = struct.unpack_from('<I4s', payload, bin_start-8)
    if tag != b'BIN\x00' or bin_start+length != len(payload) or len(doc['buffers']) != 1:
        raise ValueError('The source VRMA needs a single embedded binary chunk')
    binary = bytearray(payload[bin_start:])
    original = deepcopy(doc)
    animation = doc['animations'][0]
    changed = sorted(binding['bone'] for binding in bindings if stats['changes'][binding['bone']])
    if changed:
        input_id = _append_accessor(doc, binary, times, 'SCALAR', bounds=(times[0], times[-1]))
        for index, binding in enumerate(bindings):
            if binding['bone'] not in changed:
                continue
            rotations = []
            previous = None
            for frame in values:
                rotation = frame[index]
                if previous is not None and sum(a*b for a,b in zip(previous,rotation,strict=True)) < 0:
                    rotation = [-component for component in rotation]
                rotations.extend(rotation)
                previous = rotation
            output_id = _append_accessor(doc, binary, rotations, 'VEC4')
            sampler = len(animation['samplers'])
            if binding['channel'] is None:
                animation['channels'].append({'sampler': sampler, 'target': {'node': binding['node'], 'path': 'rotation'}})
            else:
                animation['channels'][binding['channel']]['sampler'] = sampler
            animation['samplers'].append(dict(input=input_id, output=output_id, interpolation='LINEAR'))
    doc['buffers'][0]['byteLength'] = len(binary)
    doc.setdefault('extras', {})['petgenMotionFit'] = {'sourceSha256': source_sha, 'modelSha256': model_sha}
    header = json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    header += b' '*(-len(header)%4)
    output.write_bytes(struct.pack('<4sII', b'glTF', 2, 28+len(header)+len(binary))+
                       struct.pack('<I4s', len(header), b'JSON')+header+
                       struct.pack('<I4s', len(binary), b'BIN\x00')+binary)
    parsed = parse_glb(output, 'VRMC_vrm_animation')
    before = original['animations'][0]
    after = parsed['animations'][0]
    prefix = after['channels'][:len(before['channels'])]
    altered = {index for index,(a,b) in enumerate(zip(before['channels'], prefix, strict=True)) if a != b}
    expected = {binding['channel'] for binding in bindings if binding['bone'] in changed and binding['channel'] is not None}
    added = [item['target'] for item in after['channels'][len(before['channels']):]]
    expected_added = [{'node': item['node'], 'path': 'rotation'} for item in bindings
                      if item['bone'] in changed and item['channel'] is None]
    unchanged_prefixes = all(parsed[key][:len(original[key])] == original[key] for key in ('accessors', 'bufferViews'))
    if (altered != expected or added != expected_added or before['samplers'] != after['samplers'][:len(before['samplers'])] or
            not unchanged_prefixes or parsed['animations'][1:] != original['animations'][1:] or
            binary[:length] != payload[bin_start:]):
        raise ValueError('The bake changed an original motion curve or resource')
    return changed


def _contact_envelope(times, measured):
    """Approach a measured clearance smoothly on both sides of each contact."""
    result = [[0., 0.] for _ in times]
    for time, row in zip(times, measured, strict=True):
        for side, amount in enumerate(row):
            if amount <= 0:
                continue
            sigma = .07 + .42 * amount
            start = bisect_left(times, time - 5 * sigma)
            end = bisect_right(times, time + 5 * sigma)
            for j in range(start, end):
                advance = amount * math.exp(-.5 * ((times[j] - time) / sigma) ** 2)
                result[j][side] = max(result[j][side], advance)
    return result


def _front_fit(worker, outfit, action, bindings, motion, clearance):
    script = (SKILL_ROOT / 'assets/audit/front_contact.js').read_text(encoding='utf-8')
    with _review_page(worker) as page:
        def prepare():
            page.evaluate(OPEN_PLAYER, outfit)
            started = page.evaluate(PREPARE, dict(action=action, motionURL='/'+motion['url'],
                                                  bindings=bindings, measureOnly=True))
            info = page.evaluate(script, clearance)
            return started, info

        started, info = prepare()
        times, regular, authored = _times(started['duration'], started['sourceTimes'])
        measured = []
        for i in range(0, len(times), AUTHORING_BATCH):
            measured.extend(page.evaluate('q=>frontBatch(q)', dict(times=times[i:i+AUTHORING_BATCH])))
        distances = _contact_envelope(times, measured)
        page.evaluate('() => reviewPlayer.dispose()')
        prepare()
        crossings = []
        for i in range(0, len(times), AUTHORING_BATCH):
            crossings.extend(page.evaluate('q=>frontBatch(q)', dict(times=times[i:i+AUTHORING_BATCH],
                             distances=distances[i:i+AUTHORING_BATCH], checkCrossing=True)))
        allowance = _contact_envelope(times, crossings)
        distances = [[d + extra for d, extra in zip(row, margin, strict=True)]
                     for row, margin in zip(distances, allowance, strict=True)]
        page.evaluate('() => reviewPlayer.dispose()')
        prepare()
        values = []
        for i in range(0, len(times), AUTHORING_BATCH):
            values.extend(page.evaluate('q=>frontBatch(q)', dict(times=times[i:i+AUTHORING_BATCH],
                                                             distances=distances[i:i+AUTHORING_BATCH])))
        clock = page.evaluate('() => reviewPlayer.snapshot()')
        changes = page.evaluate('() => motionFit.stats.changes')
        stats = dict(changes=changes, surfaceSamples=info['samples'], heightMeters=info['height'],
                     sleeveContactSamples=[sum(row[s] > 0 for row in crossings) for s in (0, 1)],
                     sourceContactSamples=[sum(row[s] > 0 for row in measured) for s in (0, 1)],
                     maxRequestedClearanceMeters=list(map(max, zip(*measured))))
        if clearance:
            stats['sleeveFit'] = clearance
        return times, values, stats, clock, regular, authored


def fit_motion(library, revision, outfit, action, output, *, worker_dist=None, first_pass=None, front_contact=False):
    """Use the isolated contact authoring player and return an unactivated VRMA fit."""
    library = Path(library).resolve()
    output = Path(output).resolve()
    if output.is_relative_to(library):
        raise ValueError('Save the derived animation outside its immutable source library')
    base, manifest = verify(library, revision)
    if outfit not in manifest['outfits'] or action not in manifest['actions']:
        raise ValueError('Unknown outfit or source action')
    model = manifest['outfits'][outfit]['model']
    motion = manifest['actions'][action]['motion']
    source = base/motion['url']
    doc = parse_glb(source, 'VRMC_vrm_animation')
    bindings = _bindings(doc)
    if not bindings:
        raise ValueError('The source VRMA does not animate any of the six arm rotation bones')
    if front_contact and first_pass is not None:
        raise ValueError('Choose front contact or a previously baked first pass')
    dist = Path(worker_dist or SKILL_ROOT/'assets/vrm-fit/dist')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='vrm-fit-', dir=output.parent, ignore_cleanup_errors=True) as temp:
        first_stats = None
        if front_contact:
            # Use only the unmodified source action, even when the input revision already has fits.
            worker = base
            if outfit in manifest['actions'][action].get('fits', {}):
                player = Path(temp)/'player'
                for relative in manifest['player']:
                    (player/relative).parent.mkdir(parents=True, exist_ok=True)
                    copyfile(base/relative, player/relative)
                library_path = Path(temp)/'library'
                frozen = build(library_path, [(outfit, base/model['url'])], [(action, action, source)], player)
                worker, _ = verify(library_path, frozen['revision'])
            extras = parse_glb(base/model['url'], 'VRMC_vrm').get('extras', {})
            clearance = extras.get('petgenSleeveFit')
            times, values, stats, clock, regular_count, authored_count = _front_fit(
                worker, outfit, action, bindings, motion, clearance)
        else:
            if not (dist/'host.js').is_file():
                raise ValueError('Build the offline authoring worker in assets/vrm-fit before fitting motion')
            worker_dist_snapshot = copytree(dist, Path(temp)/'player')
            if first_pass is not None:
                raw = Path(first_pass)
                basis = parse_glb(raw, 'VRMC_vrm_animation').get('extras', {}).get('petgenMotionFit')
                if basis != {'sourceSha256': motion['sha256'], 'modelSha256': model['sha256']}:
                    raise ValueError('The first offline fit uses a different source motion or model')
            else:
                frozen = build(Path(temp)/'library', [(outfit, base/model['url'])], [(action, action, source)], worker_dist_snapshot)
                worker, _ = verify(Path(temp)/'library', frozen['revision'])
                raw_times, raw_values, first_stats, _, _, _ = _bake(worker, outfit, action, bindings, motion, model['sha256'])
                raw = Path(temp)/'first-pass.vrma'
                _write_motion(source, deepcopy(doc), raw, raw_times, raw_values, bindings, first_stats, model['sha256'], motion['sha256'])
            times, values, stats, clock, regular_count, authored_count = _stabilize(
                base, model, motion, raw, outfit, bindings, temp, worker_dist_snapshot,
            )
        pending = Path(temp)/'fitted.vrma'
        changed = _write_motion(source, doc, pending, times, values, bindings, stats, model['sha256'], motion['sha256'])
        pending.replace(output)
    report = {
        'outfit': outfit, 'action': action, 'sourceRevision': revision, 'sourceSha256': motion['sha256'],
        'modelSha256': model['sha256'], 'fitSha256': sha256(output), 'durationSeconds': times[-1], 'rateHz': RATE,
        'samples': len(times), 'regularSampleCount': regular_count, 'sourceKeyCount': authored_count, 'bonesChanged': changed,
        'bonesWithAddedRotation': sorted(b['bone'] for b in bindings if b['channel'] is None and b['bone'] in changed),
        'bonesOutsideSourceArmChains': sorted(set(BONES)-{b['bone'] for b in bindings}),
        'method': 'front-contact' if front_contact else 'volume',
        'clock': clock, 'stats': stats, 'firstPassStats': first_stats, 'output': str(output),
    }
    output.with_suffix('.fit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--library', required=True)
    args.add_argument('--revision', required=True)
    args.add_argument('--outfit', required=True)
    args.add_argument('--action', required=True)
    args.add_argument('--output', required=True)
    args.add_argument('--worker-dist')
    args.add_argument('--front-contact', action='store_true')
    args.add_argument('--first-pass', help='Stabilize an existing fit using source poses and the ordinary player')
    print(json.dumps(fit_motion(**vars(args.parse_args())), indent=2))
