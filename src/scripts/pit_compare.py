#!/usr/bin/env python3
"""Fly HIRE 3D (autonomous_flight's dynamic_exploration, preset gain) and the learned 3D planner (ari3d_world.launch)
in the excavation pits from the same simulator and spawn, and score both the same way (pit_scorer.py).

Each run gets a fresh sim (uav_simulator's start_<pit>.launch, as autonomous_flight's run_batch.py starts it for HIRE)
on its own ROS and Gazebo masters, so a sim started by hand or by run_batch.py is left alone. Per run:
<out>/<pit>_<planner>_<repeat>/ with score.csv (pit_scorer.py), the planners' logs and own records, and a row in
<out>/results.csv. Run again with the same --out to carry on; finished runs are skipped.

  source ~/ws_3d/devel/setup.bash
  rosrun rl_planner pit_compare.py --checkpoint ~/rl/ari3d_checkpoints/stage1d_release/checkpoint.pth
  rosrun rl_planner pit_compare.py --pits excavation_slab --planners ari3d --repeats 1 --out ~/mission_runs/ari3d_gplanner/ari3d_vs_hire_pit_compare/smoke

Planners: hire3d; ari3d (flown by ari3d_mission.py along straight lattice legs, its own map); ari3d_bs (the same policy
flown by HIRE's flight stack, ari3d_world.launch flight:=bspline: one B-spline per route through its nodes, stopping at
the decision node, on map_manager's 0.4 m map, which is also the planner's map). ari3d_bs is the fair comparison with
hire3d: only the decision-maker differs. ari3d_bs_own: the same, but the policy reads its own training-rule map (cast
from the lidar in the planner) instead of map_manager's: the outcome check for using one map.
"""
import argparse
import csv
import glob
import json
import os
import signal
import subprocess
import threading
import time

HOME = os.path.expanduser('~')
PY = os.path.join(HOME, '.venvs/ariadne/bin/python')
HERE = os.path.dirname(os.path.abspath(__file__))
TRUTH = next((d for d in (os.path.join(HOME, 'mission_runs/ari3d_gplanner/ari3d_pits'),
                          os.path.join(HOME, 'mission_runs/ari3d_pits')) if os.path.isdir(d)),
             os.path.join(HOME, 'mission_runs/ari3d_gplanner/ari3d_pits'))
# spawn = start_<pit>.launch's; pit box = HIRE's progress_region (cfg/dynamic_exploration); map box = the learned planner's
# Map3D box (pit plus the start apron, multiples of 0.4 m); start = the lattice node the learned planner takes off to
PITS = {
    'excavation_slab': dict(spawn=[5.0, 2.0, 0.2], pit_min=[0.2, 5.2, -9.8], pit_max=[9.8, 34.8, 0.0],
                            map_origin=[-2.0, 0.0, -10.4], map_size=[14.0, 38.0, 13.6], start=[5.0, 2.0, 1.0]),
    'excavation1': dict(spawn=[6.0, 2.0, 0.2], pit_min=[0.2, 5.2, -15.8], pit_max=[11.8, 28.8, 0.0],
                        map_origin=[-2.0, 0.0, -16.4], map_size=[16.0, 32.0, 19.6], start=[6.0, 2.0, 1.0]),
}
# the learned planners: ari3d_world.launch arguments (dynamicExploration flies the 'flight:=bspline' ones, as it does
# HIRE 3D, and writes their run CSV on landing; ari3d_mission.py flies 'ari3d')
ARI3D_ARGS = {'ari3d': [], 'ari3d_bs': ['flight:=bspline'], 'ari3d_bs_own': ['flight:=bspline', 'map_source:=own']}
# B-spline flight keeps 2 voxels of clearance: a start node 1.0 m over the apron is too close to the ground's surface
# voxel (it reaches 0.4 m up), so those runs start at 1.4 m (lattice heights 1.4, -0.2, -1.8, ...)
BS_START_Z = 1.4
# --entry hire: the learned planners fly HIRE 3D's entry waypoints too (dynamic_exploration's pit configs end at
# (x, 8, -2)) and start at the lattice node there; -1.8 keeps the lattice heights of the 1.4 m start
ENTRY_START = {'excavation_slab': [5.0, 8.0, -1.8], 'excavation1': [3.0, 8.0, -1.8]}
ROS_PORT, GAZEBO_PORT = 11431, 11565
FIELDS = ['run', 'pit', 'planner', 'repeat', 'status', 'wall_s', 't_s', 'flown_m', 'volume_pct', 'surface_pct',
          't90_s', 'm90', 't95_s', 'm95', 'checkpoint']
stop = threading.Event()


def lj(v):
    return '[' + ', '.join('%g' % x for x in v) + ']'


def run_cmd(env, args, timeout=15):
    try:
        return subprocess.run(args, env=env, capture_output=True, text=True, timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return ''


def start(args, env, log):
    f = open(log, 'w', buffering=1)
    return subprocess.Popen(args, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def stop_proc(p, wait=40):
    if p is None or p.poll() is not None:
        return
    p.send_signal(signal.SIGINT)
    try:
        p.wait(wait)
    except subprocess.TimeoutExpired:
        p.terminate()


def kill_marked(marker):
    """Processes that carry this run's environment marker (nodes can outlive roslaunch)."""
    needle = ('PIT_COMPARE_RUN=' + marker).encode()
    for sig, pause in ((signal.SIGTERM, 4), (signal.SIGKILL, 1)):
        for path in glob.glob('/proc/[0-9]*/environ'):
            try:
                with open(path, 'rb') as f:
                    if needle in f.read().split(b'\0'):
                        os.kill(int(path.split('/')[2]), sig)
            except OSError:
                pass
        time.sleep(pause)


def wait_until(check, timeout, alive=lambda: True, every=2):
    end = time.time() + timeout
    while time.time() < end and not stop.is_set() and alive():
        if check():
            return True
        time.sleep(every)
    return False


def summarize(score_csv):
    rows = list(csv.DictReader(open(score_csv))) if os.path.exists(score_csv) else []
    if not rows:
        return {}
    last = rows[-1]
    out = dict(t_s=last['t_s'], flown_m=last['flown_m'], volume_pct=last['volume_pct'], surface_pct=last['surface_pct'])
    for p in (90, 95):
        hit = next((r for r in rows if float(r['volume_pct']) >= p), None)
        out['t%d_s' % p], out['m%d' % p] = (hit['t_s'], hit['flown_m']) if hit else ('', '')
    return out


def fly(a, pit, planner, rep, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    cfg = PITS[pit]
    marker = '%s_%d' % (os.path.basename(run_dir), os.getpid())
    env = dict(os.environ, ROS_MASTER_URI='http://localhost:%d' % ROS_PORT,
               GAZEBO_MASTER_URI='http://localhost:%d' % GAZEBO_PORT, ROS_IP='127.0.0.1',
               ROS_LOG_DIR=os.path.join(run_dir, 'roslogs'), PIT_COMPARE_RUN=marker)
    row = dict.fromkeys(FIELDS, '')
    row.update(run=os.path.basename(run_dir), pit=pit, planner=planner, repeat=rep,
               checkpoint=a.checkpoint if planner in ARI3D_ARGS else '')
    sim = plan = scorer = None
    t0 = time.time()
    try:
        sim = start(['roslaunch', '-p', str(ROS_PORT), 'uav_simulator', 'start_%s.launch' % pit, 'gui:=false',
                     'keyboard:=false'], env, os.path.join(run_dir, 'sim.log'))
        if not wait_until(lambda: run_cmd(env, ['rostopic', 'echo', '-n', '1', '/CERLAB/quadcopter/odom']), 180,
                          lambda: sim.poll() is None):
            row['status'] = 'sim_failed'
            return row
        score_csv = os.path.join(run_dir, 'score.csv')
        scorer = start([PY, os.path.join(HERE, 'pit_scorer.py'), '__name:=pit_scorer',
                        '_truth:=%s/%s/truth.npz' % (TRUTH, pit), '_pit_min:=' + lj(cfg['pit_min']),
                        '_pit_max:=' + lj(cfg['pit_max']), '_out:=' + score_csv], env, os.path.join(run_dir, 'scorer.log'))
        if planner == 'hire3d':
            run_cmd(env, ['rosparam', 'set', '/autonomous_flight/run_save_dir', run_dir])
            plan = start(['roslaunch', 'autonomous_flight', 'dynamic_exploration.launch', 'map:=' + pit, 'preset:=gain',
                          'gui:=false'], env, os.path.join(run_dir, 'planner.log'))
        else:
            sx, sy, sz = cfg['spawn']
            plan = start(['roslaunch', 'rl_planner', 'ari3d_world.launch', 'sim:=false', 'name:=' + pit,
                          'spawn_x:=%g' % sx, 'spawn_y:=%g' % sy, 'spawn_z:=%g' % sz,
                          'map_origin:=' + lj(cfg['map_origin']), 'map_size:=' + lj(cfg['map_size']),
                          'start:=' + lj(cfg['start'] if planner == 'ari3d' else ENTRY_START[pit] if a.entry == 'hire'
                                         else cfg['start'][:2] + [BS_START_Z]),
                          'checkpoint:=' + a.checkpoint, 'run_dir:=' + run_dir,
                          'max_seconds:=%g' % a.timeout, 'fallback:=false'] +
                         ARI3D_ARGS[planner] + ['map:=' + pit] +
                         (['external_entry:=true'] if a.entry == 'hire' and planner != 'ari3d' else []) + a.ari3d_arg,
                         env, os.path.join(run_dir, 'planner.log'))
        alive = lambda: sim.poll() is None and plan.poll() is None
        if not wait_until(lambda: 'success: True' in run_cmd(env, ['rosservice', 'call', '/exploration/start']), 240,
                          alive, every=3):
            row['status'] = 'start_failed'
            return row
        t0 = time.time()
        if planner != 'ari3d':  # flown by dynamicExploration: it writes its run CSV on landing
            done = lambda: bool(glob.glob(os.path.join(run_dir, '*_run[0-9]*.csv')))
        else:
            done = lambda: 'LANDED' in run_cmd(env, ['rostopic', 'echo', '-n', '1', '/ari3d_mission/state'])
        sent_home = False
        while not stop.is_set():
            if done():
                row['status'] = 'landed' if not sent_home else 'timeout_then_landed'
                time.sleep(3)
                break
            if not alive():
                row['status'] = 'crashed'
                break
            s = summarize(score_csv)
            sim_t = float(s.get('t_s') or 0)
            if not sent_home and (sim_t >= a.timeout or time.time() - t0 >= 3 * a.timeout):
                run_cmd(env, ['rosservice', 'call', '/exploration/return_home'])
                sent_home, t_home = True, time.time()
            if sent_home and time.time() - t_home > 900:
                row['status'] = 'timeout_no_landing'
                break
            time.sleep(10)
        return row
    finally:
        row['wall_s'] = round(time.time() - t0)
        stop_proc(plan)
        stop_proc(scorer, 15)
        stop_proc(sim)
        kill_marked(marker)
        row.update(summarize(os.path.join(run_dir, 'score.csv')))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pits', nargs='+', default=['excavation_slab', 'excavation1'], choices=sorted(PITS))
    ap.add_argument('--planners', nargs='+', default=['hire3d', 'ari3d'], choices=['hire3d'] + sorted(ARI3D_ARGS))
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--checkpoint', default=os.path.join(HOME, 'rl/ari3d_checkpoints/stage1d_release/checkpoint.pth'))
    ap.add_argument('--timeout', type=float, default=1200, help='mission seconds (sim time) before it is sent home')
    ap.add_argument('--out', default=os.path.join(HOME, 'mission_runs/ari3d_gplanner/ari3d_vs_hire_pit_compare/' + time.strftime('%Y%m%d_%H%M%S')))
    ap.add_argument('--entry', choices=['start', 'hire'], default='start',
                    help="learned B-spline planners: 'start' = fly to the start node on the rim (as in training); "
                         "'hire' = fly HIRE 3D's entry waypoints into the pit first and start there (same as HIRE)")
    ap.add_argument('--ari3d-arg', action='append', default=[], metavar='NAME:=VALUE',
                    help='extra ari3d_world.launch argument, e.g. check_refresh:=true (repeatable)')
    a = ap.parse_args()
    a.checkpoint = os.path.abspath(os.path.expanduser(a.checkpoint))
    os.makedirs(a.out, exist_ok=True)
    res = os.path.join(a.out, 'results.csv')
    done = {r['run'] for r in csv.DictReader(open(res))} if os.path.exists(res) else set()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    for rep in range(1, a.repeats + 1):
        for pit in a.pits:
            for planner in a.planners:
                name = '%s_%s_%d' % (pit, planner, rep)
                if name in done or stop.is_set():
                    continue
                print(time.strftime('%H:%M:%S'), 'start', name, flush=True)
                row = fly(a, pit, planner, rep, os.path.join(a.out, name))
                new = not os.path.exists(res)
                with open(res, 'a', newline='') as f:
                    w = csv.DictWriter(f, FIELDS)
                    if new:
                        w.writeheader()
                    w.writerow(row)
                print(time.strftime('%H:%M:%S'), name, json.dumps({k: row[k] for k in FIELDS[4:11]}), flush=True)


if __name__ == '__main__':
    main()
