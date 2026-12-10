#!/usr/bin/env python3
"""Planner-independent score of an exploration run in a pit world: what the lidar has seen of the pit.

Runs next to any planner (HIRE / DEP, ARiADNE 3D, ...) on the same sim. It casts every /cloud_registered_body cloud
(through TF into ~frame) into its own voxel map at ~cell (0.4 m, the learned planner's CELL_SIZE), exactly as
ari3d_planner.py does (free along each ray up to ~range, occupied at a return within range; rays without a return
are dropped), and compares that map with the world's ground truth (~truth: voxel_world VoxelWorld.save npz made by
voxel_world/scripts/voxelize_sdf.py from the world's SDF).

  volume %   pit cells (inside ~pit_min..~pit_max) that hold no solid in the ground truth (solid grown by one truth
             voxel, as ari3d_planner's explored volume) and that the map knows as free
  surface %  surface cells (ground truth solid next to the pit's free cells, inside the pit box grown by
             ~surface_margin) that the map knows as occupied: walls, floor, slab and columns seen from inside the pit
  flown      metres along /CERLAB/quadcopter/odom since the scorer started
  clearance  drone centre to the nearest ground-truth solid, at every odom message (the row holds the closest since
             the previous row); take-off and landing near the spawn are left out

Writes ~out (CSV, one row every ~period s of sim time: t_s, flown_m, volume_pct, surface_pct, x, y, z) and prints a
summary line on shutdown. Usage (any planner, same master):
  rosrun rl_planner pit_scorer.py _truth:=~/mission_runs/ari3d_pits/excavation_slab/truth.npz \
      _pit_min:='[0.2, 5.2, -9.8]' _pit_max:='[9.8, 34.8, 0.0]' _out:=run_score.csv
"""
import math
import json
import csv
import os
import sys
import threading

import numpy as np
import rospy
import tf2_ros
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2

UNKNOWN, FREE, OCC = 0, 1, 2


def expand(p):
    return os.path.abspath(os.path.expanduser(p))


def cloud_xyz(msg):
    off = {f.name: f.offset for f in msg.fields}
    dt = np.dtype({'names': ['x', 'y', 'z'], 'formats': ['<f4'] * 3,
                   'offsets': [off['x'], off['y'], off['z']], 'itemsize': msg.point_step})
    a = np.frombuffer(msg.data, dtype=dt, count=msg.width * msg.height)
    xyz = np.stack([a['x'], a['y'], a['z']], 1).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


def quat_matrix(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Scorer:
    def __init__(self):
        from scipy import ndimage
        voxel = expand(rospy.get_param('~voxel_world_src', '~/ws_3d/src/CERLAB-UAV-Autonomy/voxel_world/src'))
        sys.path.insert(0, voxel)
        global traverse
        from voxel_world.fast import traverse
        t = np.load(expand(rospy.get_param('~truth')))
        tocc, torigin, tres = t['occupied'].astype(bool), t['origin'].astype(float), float(t['resolution'])
        self.res = float(rospy.get_param('~cell', 0.4))
        self.range = float(rospy.get_param('~range', 16.0))
        self.min_range = float(rospy.get_param('~min_range', 0.3))
        self.frame = rospy.get_param('~frame', 'map')
        k = int(round(self.res / tres))
        assert abs(k * tres - self.res) < 1e-6, 'cell must be a whole multiple of the truth resolution'
        self.origin = torigin
        nz, ny, nx = (np.array(tocc.shape) // k)
        self.shape_xyz = np.array([nx, ny, nz])
        tocc = tocc[:nz * k, :ny * k, :nx * k]
        grown = ndimage.binary_dilation(tocc, np.ones((3, 3, 3), bool))
        solid = grown.reshape(nz, k, ny, k, nx, k).any(axis=(1, 3, 5))      # cells holding any (grown) solid
        any_occ = tocc.reshape(nz, k, ny, k, nx, k).any(axis=(1, 3, 5))
        free_t = ~solid
        cz, cy, cx = [(np.arange(n) + 0.5) * self.res + torigin[q] for q, n in ((2, nz), (1, ny), (0, nx))]
        lo, hi = np.array(rospy.get_param('~pit_min'), float), np.array(rospy.get_param('~pit_max'), float)
        inside = lambda lo, hi: (((cz >= lo[2]) & (cz <= hi[2]))[:, None, None] & ((cy >= lo[1]) & (cy <= hi[1]))[None, :, None]
                                 & ((cx >= lo[0]) & (cx <= hi[0]))[None, None, :])
        self.vol_mask = inside(lo, hi) & free_t
        m = float(rospy.get_param('~surface_margin', 0.8))
        # only faces of the pit's own free space: the walls are thin boxes with empty space behind them, whose back
        # faces no drone inside the pit can see
        near_free = ndimage.binary_dilation(self.vol_mask, np.ones((3, 3, 3), bool)) & any_occ
        self.surf_mask = inside(lo - m, hi + m) & near_free
        self.vol_total, self.surf_total = int(self.vol_mask.sum()), int(self.surf_mask.sum())
        self.map = np.zeros((nz, ny, nx), np.int8)
        # closest obstacle: drone centre to the nearest ground-truth solid (truth voxels), every odom message; take-off
        # and landing (within ~ignore_near_spawn m of the first odom position) are left out
        self.edt = ndimage.distance_transform_edt(~t['occupied'].astype(bool)) * tres
        self.tres, self.tshape = tres, np.array(t['occupied'].shape[::-1])
        self.ignore_spawn = float(rospy.get_param('~ignore_near_spawn', 1.5))
        self.spawn, self.clear_tick, self.clear_min = None, np.inf, np.inf
        self.lock = threading.Lock()
        self.flown, self.last, self.pos, self.t0 = 0.0, None, None, None
        self.clouds = 0
        self.out = expand(rospy.get_param('~out', '~/mission_runs/pit_score.csv'))
        os.makedirs(os.path.dirname(self.out), exist_ok=True)
        self.f = open(self.out, 'w', newline='')
        self.w = csv.writer(self.f)
        self.w.writerow(['t_s', 'flown_m', 'volume_pct', 'surface_pct', 'x', 'y', 'z', 'clouds', 'clearance_m'])
        self.tf_buf = tf2_ros.Buffer(rospy.Duration(30))
        tf2_ros.TransformListener(self.tf_buf)
        rospy.Subscriber(rospy.get_param('~odom_topic', '/CERLAB/quadcopter/odom'), Odometry, self.odom_cb, queue_size=50)
        rospy.Subscriber(rospy.get_param('~cloud_topic', '/cloud_registered_body'), PointCloud2, self.cloud_cb,
                         queue_size=2, buff_size=2 ** 24)
        rospy.Timer(rospy.Duration(float(rospy.get_param('~period', 1.0))), self.tick)
        # track.csv (10 Hz pose, yaw, setpoint) and events.csv (routes, trajectories, mission state) beside score.csv,
        # for splitting stops into waiting / deciding / turning. Named after the score file, so runs sharing a folder
        # keep their own: <dir>/score.csv -> track.csv, events.csv; <dir>/<stamp>_<pit>_score.csv -> <stamp>_<pit>_track.csv
        stem = os.path.splitext(self.out)[0]
        prefix = stem[:-len('score')] if stem.endswith('score') else stem + '_'
        self.tf_ = open(prefix + 'track.csv', 'w', newline=''); self.tw = csv.writer(self.tf_)
        self.tw.writerow(['t_s', 'stamp', 'x', 'y', 'z', 'yaw_deg', 'target_yaw_deg', 'target_speed', 'flown_m'])
        self.ef = open(prefix + 'events.csv', 'w', newline=''); self.ew = csv.writer(self.ef)
        self.ew.writerow(['t_s', 'stamp', 'event', 'detail'])
        self.track_dt = float(rospy.get_param('~track_period', 0.1))
        self.track_last, self.target, self.state = -1.0, None, None
        self.last_path = {}
        from nav_msgs.msg import Path
        from std_msgs.msg import String
        try:
            from tracking_controller.msg import Target
            rospy.Subscriber('/autonomous_flight/target_state', Target, self.target_cb, queue_size=10)
        except ImportError:
            pass
        rospy.Subscriber('/ari3d/route', Path, lambda m: self.path_event('route', m), queue_size=10)
        rospy.Subscriber('/dynamicExploration/bspline_trajectory', Path, lambda m: self.path_event('bspline', m),
                         queue_size=10)
        rospy.Subscriber('/exploration/status', String, self.status_cb, queue_size=10)
        rospy.on_shutdown(self.finish)
        rospy.loginfo('[pit_scorer] %d pit cells, %d surface cells -> %s' % (self.vol_total, self.surf_total, self.out))

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        p = np.array([p.x, p.y, p.z])
        if self.t0 is None:
            self.t0 = msg.header.stamp.to_sec()
        if self.last is not None:
            self.flown += float(np.linalg.norm(p - self.last))
        self.last = self.pos = p
        if self.spawn is None:
            self.spawn = p.copy()
        if np.linalg.norm(p - self.spawn) > self.ignore_spawn:
            i = np.clip(np.floor((p - self.origin) / self.tres).astype(int), 0, self.tshape - 1)
            c = float(self.edt[i[2], i[1], i[0]]) - self.tres / 2
            self.clear_tick, self.clear_min = min(self.clear_tick, c), min(self.clear_min, c)
        try:
            self.track(msg)
        except Exception as e:
            rospy.logwarn_throttle(10, '[pit_scorer] track: %s' % e)

    def rel(self):
        return rospy.get_time() - self.t0 if self.t0 is not None else float('nan')

    def event(self, name, detail):
        self.ew.writerow(['%.2f' % self.rel(), '%.2f' % rospy.get_time(), name, detail])
        self.ef.flush()

    def target_cb(self, m):
        v = m.velocity
        self.target = (math.degrees(m.yaw), math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z))

    def path_event(self, name, m):
        try:
            if not m.poses:
                return self.event(name, 'empty')
            a, b = m.poses[0].pose.position, m.poses[-1].pose.position
            detail = '%d poses %.2f %.2f %.2f -> %.2f %.2f %.2f' % (len(m.poses), a.x, a.y, a.z, b.x, b.y, b.z)
            if self.last_path.get(name) != detail:  # the B-spline topic repeats the current trajectory at ~30 Hz
                self.last_path[name] = detail
                self.event(name, detail)
        except Exception as e:
            rospy.logwarn_throttle(10, '[pit_scorer] %s event: %s' % (name, e))

    def status_cb(self, m):
        try:
            st = json.loads(m.data).get('state')
        except Exception:
            return
        if st != self.state:
            self.state = st
            self.event('state', st)

    def track(self, msg):
        t = msg.header.stamp.to_sec()
        if t - self.track_last < self.track_dt:
            return
        self.track_last = t
        q = msg.pose.pose.orientation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        ty, ts = self.target if self.target else ('', '')
        self.tw.writerow(['%.2f' % (t - self.t0), '%.2f' % t, '%.3f' % self.pos[0], '%.3f' % self.pos[1],
                          '%.3f' % self.pos[2], '%.1f' % yaw, ty if ty == '' else '%.1f' % ty,
                          ts if ts == '' else '%.2f' % ts, '%.2f' % self.flown])

    def cloud_cb(self, msg):
        try:
            t = self.tf_buf.lookup_transform(self.frame, msg.header.frame_id, msg.header.stamp, rospy.Duration(0.2))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return
        pts = cloud_xyz(msg)
        pts = pts[np.linalg.norm(pts, axis=1) > self.min_range]
        if len(pts) == 0:
            return
        R = quat_matrix(t.transform.rotation)
        tr = t.transform.translation
        s = np.array([tr.x, tr.y, tr.z])
        with self.lock:
            self.integrate(s - self.origin, pts @ R.T + s - self.origin)
            self.clouds += 1

    def integrate(self, s, ends):
        res, shape, known = self.res, self.shape_xyz, self.map
        if not np.all((s >= 0) & (s < shape * res)):
            return  # the sensor is outside the scored box (it never is in a pit run, apart from the apron edge)
        d = ends - s
        r = np.linalg.norm(d, axis=1)
        hit = r <= self.range
        ends = np.where(hit[:, None], ends, s + d / r[:, None] * self.range)
        ev = np.floor(ends / res).astype(np.int64)
        _, keep = np.unique(ev, axis=0, return_index=True)
        ends, hit, ev = ends[keep], hit[keep], ev[keep]
        ray, x, y, z = traverse(s, ends, np.zeros(3), res, shape)
        if len(ray) == 0:
            return
        is_end = (x == ev[ray, 0]) & (y == ev[ray, 1]) & (z == ev[ray, 2])
        occ = is_end & hit[ray]
        f = ~occ
        cur = known[z[f], y[f], x[f]]
        known[z[f], y[f], x[f]] = np.where(cur == OCC, OCC, FREE)
        known[z[occ], y[occ], x[occ]] = OCC

    def scores(self):
        with self.lock:
            v = 100.0 * np.count_nonzero(self.map[self.vol_mask] == FREE) / max(1, self.vol_total)
            s = 100.0 * np.count_nonzero(self.map[self.surf_mask] == OCC) / max(1, self.surf_total)
        return v, s

    def tick(self, _):
        if self.t0 is None or self.pos is None:
            return
        v, s = self.scores()
        self.w.writerow(['%.1f' % (rospy.get_time() - self.t0), '%.2f' % self.flown, '%.2f' % v, '%.2f' % s,
                         '%.2f' % self.pos[0], '%.2f' % self.pos[1], '%.2f' % self.pos[2], self.clouds,
                         '' if np.isinf(self.clear_tick) else '%.2f' % self.clear_tick])
        self.clear_tick = np.inf  # each row: the closest approach since the last row
        self.f.flush()

    def finish(self):
        v, s = self.scores()
        self.f.flush()
        self.tf_.flush(); self.ef.flush()
        print('[pit_scorer] final: flown %.1f m, volume %.2f %%, surface %.2f %%, closest obstacle %.2f m, %d clouds -> %s'
              % (self.flown, v, s, self.clear_min, self.clouds, self.out), flush=True)


if __name__ == '__main__':
    rospy.init_node('pit_scorer')
    Scorer()
    rospy.spin()
