#!/usr/bin/env python3
"""The learned 3D exploration planner (ARiADNE 3D, docs/PLAN_3D.md in hirotakayin/large-scale-DRL-exploration) on ROS.

It runs the training code itself (env3d.Map3D, node_manager3d, agent3d, model; ~training_dir, a checkout of branch
3d-learning) on a voxel map it builds from the lidar, so the policy sees the same inputs as in training:

  map        Map3D at the training resolution (CELL_SIZE, 0.4 m) over a fixed box: ~course (an evaluation course
             folder from voxel_world's make_courses.py: course.npz gives the box and the start) or ~map_origin,
             ~map_size and ~start (world metres). Every cloud (/cloud_registered_body, lidar frame, through TF into
             ~frame) is cast in: voxels along each ray up to SENSOR_RANGE become free, the voxel of a return within
             range occupied (occupied stays occupied). Rays the simulated Mid-360 reports as points at the sensor
             (no return) carry no direction and are dropped. With ~map_service (map_manager's GetOccupancyBox, its
             learned-run config applies the same rule) no cloud is cast here: the box is fetched before each decision.
             ~clearance (voxels, CLEARANCE_3D) sets the free configuration space the lattice lives in: 1 as in
             training; 2 when HIRE's B-spline flies the routes, so nodes keep the margin that planner needs.
  decision   only when asked (service /ari3d/next, called by ari3d_mission.py or dynamicExploration's external-planner
             mode when the drone reached the last target), after two more clouds have arrived (the scan at the stop),
             at the lattice node it was sent to, like a stop in training: the drone's clearance box counts as free,
             cfree and frontiers are recomputed, the dead-frontier count advances (looked_from), the graph is updated,
             and the policy (argmax) picks a neighbouring column; ~fallback takes the greedy explorer's first hop when
             no neighbour has utility or the policy turns back (check_env3d.py --fallback). LEFTOVER_M is ~leftover_m.
             Done when no column has utility, after ~max_decisions, or (~stall_decisions N > 0, not in training) when
             the total utility and the number of columns with utility have not changed for N decisions in a row: a
             small leftover the policy never clears (excavation1 at 2 m: 3.06 in one column for 90+ decisions).
             Unlike training the map also grows between stops, since the lidar runs all the time. If the drone is
             not at that node (the flight dropped the leg), it decides from the nearest node of the last route, and a
             target whose route was dropped from that node is not chosen again from there.
  answer     Trigger response, message = JSON: {"done": bool, "from": [x, y, z] (the node decided at), "route":
             [[x, y, z], ...] (world metres, lattice nodes after it), "target": [x, y, z], "fallback": bool,
             "plan_time": s, "reason": str}. /ari3d/home: {"ok", "from", "route", "route_m", "reason"}.

Publishes /ari3d/start (latched PointStamped: the lattice node to take off to), /ari3d/route (Path), /ari3d/status
(JSON at 1 Hz: decisions, explored volume % when the course's ground truth is known, utility, plan time, distance
flown) and /ari3d/columns (Marker: columns with utility, green if they count). Writes a run record to
~run_dir/<time>_<name>.json when exploration ends and on shutdown.
"""
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import Point, PointStamped, PoseStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import ColorRGBA, String
from std_srvs.srv import Trigger, TriggerResponse
from visualization_msgs.msg import Marker


def expand(p):
    return os.path.abspath(os.path.expanduser(p))


def setup_training_code():
    """Put the training code and voxel_world on the path and set the environment parameter.py reads."""
    training = expand(rospy.get_param('~training_dir', '~/rl/ari3d_deploy'))
    voxel = expand(rospy.get_param('~voxel_world_src', '~/ws_3d/src/CERLAB-UAV-Autonomy/voxel_world/src'))
    for d, what in ((training, 'parameter.py'), (os.path.join(voxel, 'voxel_world'), 'fast.py')):
        if not os.path.exists(os.path.join(d, what)):
            rospy.logfatal('[ari3d] missing %s in %s' % (what, d))
            sys.exit(1)
    os.environ['ENV_DIM'] = '3'
    os.environ['LEFTOVER_M'] = str(float(rospy.get_param('~leftover_m', 0.0)))
    os.environ['CLEARANCE_3D'] = str(int(rospy.get_param('~clearance', 1)))
    os.environ['NODE_RESOLUTION'] = str(float(rospy.get_param('~node_resolution', 4.0)))
    os.environ.setdefault('MPLBACKEND', 'Agg')
    sys.path[:0] = [training, voxel]
    return training


def cloud_xyz(msg):
    """(N, 3) float64 x y z of a PointCloud2 with float32 x, y, z fields."""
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


class Planner:
    def __init__(self):
        self.training_dir = setup_training_code()
        global torch, P, AG, Map3D, FREE3, OCC3, UNKNOWN3, Agent3D, PolicyNet, load_widened, traverse
        import torch
        import parameter as P
        import agent as AG
        from env3d import Map3D, FREE3, OCC3, UNKNOWN3
        from agent3d import Agent3D
        from model import PolicyNet, load_widened
        from voxel_world.fast import traverse
        torch.set_num_threads(int(rospy.get_param('~torch_threads', 2)))

        self.frame = rospy.get_param('~frame', 'map')
        self.fallback = bool(rospy.get_param('~fallback', False))
        self.max_decisions = int(rospy.get_param('~max_decisions', 300))
        self.stall_decisions = int(rospy.get_param('~stall_decisions', 0))
        self.stall_key, self.stall_count = None, 0
        self.min_range = float(rospy.get_param('~min_range', 0.3))
        # speed-ups with the same result as training's full refresh and 360-node padding (checked offline:
        # identical cfree/frontier 313/313, same action 316/316); ~check_refresh also runs the full refresh at
        # every decision and counts the voxels where the two differ (should stay 0)
        self.local_refresh = bool(rospy.get_param('~local_refresh', True))
        self.check_refresh = bool(rospy.get_param('~check_refresh', False))
        self.trim_padding = bool(rospy.get_param('~trim_padding', True))
        self.dirty = None  # [lo, hi] voxel box (x, y, z, inclusive) changed since the last refresh
        # ~map_service (e.g. /dynamic_map/get_occupancy_box): map_manager's map IS the map. No clouds are cast here; before
        # every decision (and the route home) the box is fetched from it. Its config must use this map's resolution and grid
        # (rl_planner/cfg/ari3d_bspline_<pit>.yaml). Empty = cast the lidar into this node's own map, as in training.
        self.map_srv = rospy.get_param('~map_service', '')
        self.map_proxy = None
        self.res = float(P.CELL_SIZE)
        self.range = float(P.SENSOR_RANGE)
        self.lock = threading.Lock()

        # the box, the start and (for a course) the ground truth used for the explored volume
        self.name = rospy.get_param('~name', '')
        self.truth = None
        course = rospy.get_param('~course', '')
        if course:
            z = np.load(os.path.join(expand(course), 'course.npz'))
            origin, size, start = z['origin'].astype(float), z['extent'].astype(float), z['start'].astype(float)
            self.name = self.name or os.path.basename(expand(course).rstrip('/'))
            r = float(z['resolution'])
            kz, ky, kx = np.nonzero(z['explorable'])
            self.truth = np.stack([kx, ky, kz], 1) * r + r / 2 + origin  # world metres
            # solid grown by one voxel: a surface can sit inside a voxel whose centre is free (the course
            # rasterizes boxes by voxel centre), and the lidar then marks the map cell holding it occupied
            from scipy import ndimage
            oz, oy, ox = np.nonzero(ndimage.binary_dilation(z['occupied'], np.ones((3, 3, 3), bool)))
            self.truth_solid = np.stack([ox, oy, oz], 1) * r + r / 2 + origin
        else:
            origin = np.array(rospy.get_param('~map_origin'), float)
            size = np.array(rospy.get_param('~map_size'), float)
            start = np.array(rospy.get_param('~start'), float)
        self.origin = origin
        shape_xyz = np.ceil(size / self.res).astype(int)
        known = np.zeros(shape_xyz[::-1], np.int8)
        start_node = (np.floor((start - origin) / self.res) + 0.5) * self.res  # grid metres, a voxel centre
        self.map = Map3D(known, self.res, start_node, name=self.name)
        self.forced_free = np.zeros(known.shape, bool)  # the drone's clearance boxes at its stops (training counts them free)
        self.node = start_node.copy()  # the lattice node the drone is at (or was last sent to), grid metres
        self.route_nodes = [start_node.copy()]  # the last route's nodes (grid metres), for re-anchoring after a dropped leg
        self.dropped = {}  # node (grid metres, rounded) -> columns (x, y) whose route from it the flight dropped
        if self.truth is not None:
            # the map's cells (CELL_SIZE) that hold explorable space and no solid: the ones it can know as free
            cells = np.unique(np.floor((self.truth - origin) / self.res).astype(int), axis=0)
            solid = np.unique(np.floor((self.truth_solid - origin) / self.res).astype(int), axis=0)
            ok = np.all((cells >= 0) & (cells < shape_xyz), axis=1)
            cells = cells[ok]
            mixed = (cells[:, None, :] == solid[None]).all(-1).any(1) if len(cells) * len(solid) < 3e7 else \
                np.isin(cells @ [1, 10 ** 4, 10 ** 8], solid @ [1, 10 ** 4, 10 ** 8])
            self.truth_idx = cells[~mixed]
            self.truth_total = len(self.truth_idx)

        ckpt = expand(rospy.get_param('~checkpoint'))
        self.net = PolicyNet(P.NODE_INPUT_DIM, P.EMBEDDING_DIM)
        load_widened(self.net, torch.load(ckpt, map_location='cpu', weights_only=False)['policy_model'])
        self.net.eval()
        self.agent = Agent3D(self.net, 'cpu')
        self.agent.fallback_hist = []
        self.checkpoint = ckpt

        self.decisions = []
        self.done = False
        self.done_reason = ''
        self.started = None
        self.flown = 0.0
        self.last_odom = None
        self.clouds = 0  # clouds cast into this node's map
        self.cloud_time = 0.0
        self.arrivals = 0  # clouds published by the lidar (either map source): the stop-scan gate counts these
        self.fetches = 0  # ~map_service: boxes fetched from map_manager
        self.fetch_time = 0.0
        self.saved = False

        self.tf = tf2_ros.Buffer(rospy.Duration(10.0))
        tf2_ros.TransformListener(self.tf)
        self.start_pub = rospy.Publisher('/ari3d/start', PointStamped, queue_size=1, latch=True)
        self.route_pub = rospy.Publisher('/ari3d/route', Path, queue_size=1, latch=True)
        self.status_pub = rospy.Publisher('/ari3d/status', String, queue_size=1, latch=True)
        self.cols_pub = rospy.Publisher('/ari3d/columns', Marker, queue_size=1, latch=True)
        cloud_topic = rospy.get_param('~cloud_topic', '/cloud_registered_body')
        if self.map_srv:  # only count arrivals (AnyMsg: not deserialized)
            rospy.Subscriber(cloud_topic, rospy.AnyMsg, self.count_cloud, queue_size=10)
        else:  # every cloud, as map_manager takes them (a queue of 1 dropped clouds while a decision held the lock)
            rospy.Subscriber(cloud_topic, PointCloud2, self.cloud_cb, queue_size=10, buff_size=2 ** 26)
        rospy.Subscriber(rospy.get_param('~odom_topic', '/CERLAB/quadcopter/odom'), Odometry, self.odom_cb,
                         queue_size=10)
        rospy.Service('/ari3d/next', Trigger, self.next_srv)
        rospy.Service('/ari3d/home', Trigger, self.home_srv)

        s = PointStamped()
        s.header.frame_id = self.frame
        s.header.stamp = rospy.Time.now()
        s.point.x, s.point.y, s.point.z = (start_node + origin).tolist()
        self.start_pub.publish(s)
        rospy.Timer(rospy.Duration(1.0), self.status_tick)
        rospy.on_shutdown(lambda: self.save('shutdown'))
        rospy.loginfo('[ari3d] %s: grid %s at %.1f m, start node %s, checkpoint %s, LEFTOVER_M %s, fallback %s' % (
            self.name, shape_xyz.tolist(), self.res, np.round(start_node + origin, 2).tolist(), ckpt, P.LEFTOVER_M,
            self.fallback))

    # ------------------------------------------------------------------ inputs
    def odom_cb(self, msg):
        p = msg.pose.pose.position
        p = np.array([p.x, p.y, p.z])
        if self.last_odom is not None and self.started is not None and not self.done:
            self.flown += float(np.linalg.norm(p - self.last_odom))
        self.last_odom = p

    def count_cloud(self, _):
        self.arrivals += 1

    def cloud_cb(self, msg):
        self.arrivals += 1
        try:
            t = self.tf.lookup_transform(self.frame, msg.header.frame_id, msg.header.stamp, rospy.Duration(0.2))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return
        tic = time.time()
        pts = cloud_xyz(msg)
        pts = pts[np.linalg.norm(pts, axis=1) > self.min_range]
        if len(pts) == 0:
            return
        R = quat_matrix(t.transform.rotation)
        tr = t.transform.translation
        sensor = np.array([tr.x, tr.y, tr.z])
        world = pts @ R.T + sensor
        with self.lock:
            self.integrate(sensor - self.origin, world - self.origin)
        self.clouds += 1
        self.cloud_time += time.time() - tic

    def integrate(self, s, ends):
        """Cast one cloud into the map (grid metres): free along each ray, occupied at a return within range."""
        known, res = self.map.map, self.res
        shape = self.map.shape_xyz
        if not np.all((s >= 0) & (s < shape * res)):
            return
        d = ends - s
        r = np.linalg.norm(d, axis=1)
        hit = r <= self.range
        ends = np.where(hit[:, None], ends, s + d / r[:, None] * self.range)
        ev = np.floor(ends / res).astype(np.int64)
        _, keep = np.unique(ev, axis=0, return_index=True)  # one ray per end voxel
        ends, hit, ev = ends[keep], hit[keep], ev[keep]
        ray, x, y, z = traverse(s, ends, np.zeros(3), res, shape)
        if len(ray) == 0:
            return
        self.mark_dirty(np.array([x.min(), y.min(), z.min()]), np.array([x.max(), y.max(), z.max()]))
        is_end = (x == ev[ray, 0]) & (y == ev[ray, 1]) & (z == ev[ray, 2])
        occ = is_end & hit[ray]
        f = ~occ
        cur = known[z[f], y[f], x[f]]
        known[z[f], y[f], x[f]] = np.where(cur == OCC3, OCC3, FREE3)
        known[z[occ], y[occ], x[occ]] = OCC3

    def mark_dirty(self, lo, hi):
        if self.dirty is None:
            self.dirty = [lo.copy(), hi.copy()]
        else:
            np.minimum(self.dirty[0], lo, out=self.dirty[0])
            np.maximum(self.dirty[1], hi, out=self.dirty[1])

    def refresh_map(self):
        """Map3D.refresh over the box holding every voxel changed since the last decision (all the scans along the
        route, not only those at the stop), grown by CLEARANCE_3D for cfree; refresh() adds the frontier margin.
        Frontier keys (frontier minus dead) are rebuilt over the whole map either way. Returns the number of voxels
        where it differs from a full refresh (~check_refresh) or None."""
        m = self.map
        if not self.local_refresh or self.dirty is None:
            m.refresh()
            self.dirty = None
            return None
        lo, hi = self.dirty
        self.dirty = None
        c = max(1, P.CLEARANCE_3D)
        centre = (lo + hi + 1) / 2.0 * self.res
        radius = ((hi + 1 - lo) / 2.0 + c) * self.res
        m.refresh(centre, radius)
        if not self.check_refresh:
            return None
        cf, fr, keys = m.cfree.copy(), m.frontier.copy(), m.frontier_keys.copy()
        m.refresh()
        bad = int((cf != m.cfree).sum() + (fr != m.frontier).sum())
        if bad or not np.array_equal(keys, m.frontier_keys):
            rospy.logwarn('[ari3d] local refresh differs from full in %d voxels' % bad)
        return bad

    # ------------------------------------------------------------------ decisions
    def next_srv(self, _):
        if self.done:
            return TriggerResponse(True, json.dumps({'done': True, 'reason': self.done_reason}))
        try:
            self.wait_for_stop_scan()
            with self.lock:
                self.reanchor()
                if self.map_srv:
                    self.fetch_map()
                out = self.decide()
        except Exception as e:  # report it to the mission rather than dying silently
            rospy.logerr('[ari3d] decision failed: %r' % (e,))
            return TriggerResponse(False, json.dumps({'done': False, 'reason': 'decision failed: %r' % (e,)}))
        if out.get('done'):
            self.save('done')
        return TriggerResponse(True, json.dumps(out))

    def home_srv(self, _):
        """The way home over the lattice: the shortest route (known free, with the planner's clearance) from the node
        the drone was last sent to, to the start node. Message = JSON {"ok", "route" (world metres, after that node),
        "route_m", "reason"}; ok false when there is no lattice route (ari3d_mission then retraces its flown path)."""
        try:
            with self.lock:
                self.reanchor()
                if self.map_srv:
                    self.fetch_map()
                out = self.home_route()
        except Exception as e:
            rospy.logerr('[ari3d] home route failed: %r' % (e,))
            out = dict(ok=False, reason='home route failed: %r' % (e,))
        rospy.loginfo('[ari3d] home: %s' % ('%.1f m, %d nodes' % (out['route_m'], len(out['route'])) if out['ok']
                                            else out['reason']))
        return TriggerResponse(True, json.dumps(out))

    def home_route(self):
        nm = self.agent.node_manager
        if getattr(nm, 'lat', None) is None or not hasattr(nm, 'here'):
            return dict(ok=False, reason='no graph yet')
        if nm.here != nm.lat.index_of(self.node):  # sent on before this: the graph from that node
            self.prepare_node(self.node)
            self.agent.update_planning_state(self.map, self.map.local_xy(self.node))
        goal = nm.lat.index_of(self.map.start)
        if not np.isfinite(nm.dist[goal]):
            return dict(ok=False, reason='the start node is not reachable on the lattice')
        path = [goal]
        while path[-1] != nm.here:
            path.append(int(nm.pred[path[-1]]))
        route = [(nm.lat.pos[j] + self.origin).tolist() for j in path[::-1][1:]]
        return dict(ok=True, route=route, route_m=round(float(nm.dist[goal]), 2), reason='',
                    **{'from': (nm.lat.pos[nm.here] + self.origin).tolist()})

    def wait_for_stop_scan(self, clouds=2, timeout=3.0):
        """Training scans at the stop and then decides: wait until `clouds` more lidar clouds have arrived since the
        request (the flight asks as soon as it reaches the node; the first ask can come before any scan at all)."""
        start, end = self.arrivals, time.time() + timeout
        while self.arrivals < start + clouds and time.time() < end and not rospy.is_shutdown():
            time.sleep(0.05)

    def reanchor(self):
        """If the drone is not at the node it was sent to (the flight dropped a leg), decide from the node of the last
        route nearest to it instead: the lattice and the policy only know lattice nodes."""
        if self.last_odom is None:
            return
        here = self.last_odom - self.origin
        if np.linalg.norm(here - self.node) <= 1.0:
            return
        key = tuple(np.round(self.route_nodes[0], 2))
        self.dropped.setdefault(key, set()).add(tuple(np.round(self.node[:2], 2)))
        near = min(self.route_nodes, key=lambda q: np.linalg.norm(q - here))
        rospy.logwarn('[ari3d] drone at %s, %.1f m from its node %s: deciding from route node %s' % (
            np.round(self.last_odom, 2).tolist(), np.linalg.norm(here - self.node),
            np.round(self.node + self.origin, 2).tolist(), np.round(near + self.origin, 2).tolist()))
        self.node = np.asarray(near, float).copy()

    def fetch_box(self):
        """map_manager's cells over this map's box, as a known array of this map's shape (UNKNOWN3 / FREE3 / OCC3)."""
        from geometry_msgs.msg import Point as P3
        lo = self.origin + 0.5 * self.res
        hi = self.origin + (self.map.shape_xyz - 0.5) * self.res
        r = self.map_proxy(P3(*lo), P3(*hi))
        if abs(r.resolution - self.res) > 1e-6:
            raise RuntimeError('map_manager resolution %.3f, planner %.3f' % (r.resolution, self.res))
        off = (np.array([r.origin.x, r.origin.y, r.origin.z]) - self.origin) / self.res
        if np.abs(off - np.round(off)).max() > 1e-3:
            raise RuntimeError('map_manager grid is not aligned with the planner grid (offset %s voxels)' % off)
        off = np.round(off).astype(int)
        n = np.array(r.size, int)
        other = np.full(self.map.map.shape, UNKNOWN3, np.int8)
        if n.min() > 0:
            cells = np.frombuffer(r.cells, np.uint8).reshape(n[2], n[1], n[0])  # uint8[] arrives as bytes
            code = np.array([UNKNOWN3, FREE3, OCC3], np.int8)[cells]
            a = np.maximum(off, 0); b = np.minimum(off + n, self.map.shape_xyz)  # overlap, planner voxels (x, y, z)
            if np.all(b > a):
                other[a[2]:b[2], a[1]:b[1], a[0]:b[0]] = code[a[2] - off[2]:b[2] - off[2], a[1] - off[1]:b[1] - off[1],
                                                              a[0] - off[0]:b[0] - off[0]]
        other[self.forced_free & (other == UNKNOWN3)] = FREE3
        return other

    def fetch_map(self):
        """~map_service: map_manager's map becomes this map; the changed voxels go into the next local refresh."""
        if self.map_proxy is None:
            from map_manager.srv import GetOccupancyBox
            rospy.wait_for_service(self.map_srv, timeout=10.0)
            self.map_proxy = rospy.ServiceProxy(self.map_srv, GetOccupancyBox)
        t = time.time()
        other = self.fetch_box()
        changed = other != self.map.map
        if changed.any():
            z, y, x = np.nonzero(changed)
            self.mark_dirty(np.array([x.min(), y.min(), z.min()]), np.array([x.max(), y.max(), z.max()]))
            self.map.map[...] = other
        self.fetches += 1
        self.fetch_time += time.time() - t

    def prepare_node(self, p):
        """As at a stop in training: the drone's clearance box counts as free, then cfree and frontiers are
        recomputed. Returns (refresh seconds, local refresh difference or None)."""
        known, res = self.map.map, self.res
        i = np.floor(p / res).astype(int)
        c = max(1, P.CLEARANCE_3D)
        box = tuple(slice(max(0, i[k] - c), i[k] + c + 1) for k in (2, 1, 0))
        sub = known[box]
        sub[sub == UNKNOWN3] = FREE3  # the drone's own clearance box (the band never sees straight down)
        self.forced_free[box] = True
        self.mark_dirty(np.maximum(0, i - c), np.minimum(self.map.shape_xyz - 1, i + c))
        self.map.robot_position = p.copy()
        t = time.time()
        diff = self.refresh_map()
        return time.time() - t, diff

    def decide(self):
        tic = time.time()
        if self.started is None:
            self.started = time.time()
        p = self.node.copy()
        t_refresh, refresh_diff = self.prepare_node(p)
        self.map.looked_from(p)
        p = self.valid_node(p)
        ag = self.agent
        ag.update_planning_state(self.map, self.map.local_xy(p))
        nm = ag.node_manager
        explored = self.explored()
        key = (round(float(ag.utility.sum()), 2), int((ag.utility > 0).sum()))
        self.stall_count = self.stall_count + 1 if key == self.stall_key else 0
        self.stall_key = key
        stalled = 0 < self.stall_decisions <= self.stall_count
        if ag.utility.sum() == 0 or len(self.decisions) >= self.max_decisions or stalled:
            self.done = True
            if ag.utility.sum() == 0:
                self.done_reason = 'no column has utility'
            elif stalled:
                self.done_reason = 'utility %.2f in %d columns unchanged for %d decisions' % (
                    key[0], key[1], self.stall_count)
            else:
                self.done_reason = 'decision limit %d' % self.max_decisions
            self.publish_columns()
            return {'done': True, 'reason': self.done_reason, 'explored': explored}
        if self.trim_padding:  # the policy masks padded nodes, so padding to n + 1 instead of 360 gives the same output
            AG.NODE_PADDING_SIZE = len(ag.node_coords) + 1
        obs = ag.get_observation()
        _, _, _, _, current_edge, _ = obs
        with torch.no_grad():
            logp = self.net(*obs)
        masked = self.mask_dropped(logp, p, current_edge)
        k = int(torch.argmax(logp, dim=1).item())
        pad_check = None
        if self.check_refresh and self.trim_padding:  # the same decision with training's padding
            AG.NODE_PADDING_SIZE = P.NODE_PADDING_SIZE
            with torch.no_grad():
                logp360 = self.net(*ag.get_observation())
            k360 = int(torch.argmax(logp360, dim=1).item())
            pad_check = dict(same_action=k360 == k,
                             max_prob_diff=float((logp360.exp() - logp.exp()).abs().max()))
            if k360 != k:
                rospy.logwarn('[ari3d] trimmed padding picked action %d, 360 padding %d' % (k, k360))
        used_fallback = False
        if self.fallback:
            k2 = fallback_action(ag, current_edge, k)
            if k2 is not None:
                k, used_fallback = k2, True
        ag.fallback_hist.append(tuple(ag.node_coords[ag.current_index]))
        nxt = ag.node_coords[int(current_edge[0, k, 0].item())]
        target, length, path = nm.route_to(nxt)
        route = [(nm.lat.pos[j] + self.origin).tolist() for j in path[1:]]
        self.route_nodes = [p.copy()] + [nm.lat.pos[j].copy() for j in path[1:]]
        self.node = np.asarray(target, float).copy()
        plan_time = time.time() - tic
        rec = dict(i=len(self.decisions), t=round(time.time() - self.started, 2),
                   at=np.round(p + self.origin, 2).tolist(), target=np.round(target + self.origin, 2).tolist(),
                   route_m=round(float(length), 2), fallback=used_fallback, p=round(float(logp[0, k].exp()), 3),
                   utility=round(float(ag.utility.sum()), 2), columns_with_utility=int((ag.utility > 0).sum()),
                   plan_time=round(plan_time, 3), refresh_time=round(t_refresh, 4), explored=explored,
                   flown=round(self.flown, 1))
        if refresh_diff is not None:
            rec['refresh_diff'] = refresh_diff
        if pad_check is not None:
            rec['pad_check'] = pad_check
        if masked:
            rec['masked'] = masked
        self.decisions.append(rec)
        self.publish_route(route)
        self.publish_columns()
        rospy.loginfo('[ari3d] decision %d: %s -> %s, route %.1f m%s, plan %.2f s, explored %s' % (
            rec['i'], rec['at'], rec['target'], length, ' (fallback)' if used_fallback else '', plan_time,
            '-' if explored is None else '%.1f %%' % explored))
        return {'done': False, 'from': rec['at'], 'route': route, 'target': rec['target'], 'fallback': used_fallback,
                'plan_time': plan_time, 'route_m': length}

    def valid_node(self, p):
        """The node to decide from: p if it is in free configuration space, else the nearest lattice node that is (the
        answer's "from": the flight goes there first). With ~clearance 2 a node can lose its validity, e.g. 1 m over
        ground whose surface voxel reaches 0.4 m up, or under air never seen from above."""
        from node_manager3d import Lattice
        lat = Lattice.get(self.map.map.shape, self.res, self.map.start)
        valid = lat.valid(self.map.cfree)
        if valid[lat.index_of(p)]:
            return p
        cand = np.nonzero(valid)[0]
        if len(cand) == 0:
            return p  # nothing valid yet: the graph update refuses, and the flight asks again
        q = lat.pos[cand[np.argmin(np.linalg.norm(lat.pos[cand] - p, axis=1))]].copy()
        rospy.logwarn('[ari3d] node %s is not in free configuration space: deciding from %s' % (
            np.round(p + self.origin, 2).tolist(), np.round(q + self.origin, 2).tolist()))
        self.map.robot_position = q.copy()
        self.node = q.copy()
        return q

    def mask_dropped(self, logp, p, current_edge):
        """Targets whose route from this node the flight dropped are not chosen again from here (in place, on logp).
        Returns how many were masked; none if that would leave nothing to choose."""
        cols = self.dropped.get(tuple(np.round(p, 2)))
        if not cols:
            return 0
        ag = self.agent
        idx = [i for i in range(current_edge.shape[1])
               if tuple(np.round(ag.node_coords[int(current_edge[0, i, 0].item())], 2)) in cols]
        rest = [i for i in range(logp.shape[1]) if i not in idx]
        if not idx or not torch.isfinite(logp[0, rest]).any():
            return 0
        logp[0, idx] = -float('inf')
        return len(idx)

    def explored(self):
        """Explored volume: % of the map cells holding explorable space and no solid (the course's ground truth) that
        the map knows as free (training's metric, on the cells a CELL_SIZE map can know as free)."""
        if self.truth is None:
            return None
        ti = self.truth_idx
        free = self.map.map[ti[:, 2], ti[:, 1], ti[:, 0]] == FREE3
        return round(100.0 * free.sum() / self.truth_total, 2)

    # ------------------------------------------------------------------ outputs
    def publish_route(self, route):
        msg = Path()
        msg.header.frame_id = self.frame
        msg.header.stamp = rospy.Time.now()
        for q in [(self.decisions[-1]['at'] if self.decisions else None)] + route:
            if q is None:
                continue
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = q
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.route_pub.publish(msg)

    def publish_columns(self):
        nm = self.agent.node_manager
        if nm.lat is None:
            return
        m = Marker()
        m.header.frame_id = self.frame
        m.header.stamp = rospy.Time.now()
        m.ns, m.id, m.type, m.action = 'ari3d_columns', 0, Marker.SPHERE_LIST, Marker.ADD
        m.scale.x = m.scale.y = m.scale.z = 0.5
        m.pose.orientation.w = 1.0
        for node in nm.nodes_dict:
            d = node.data
            if d.kept < 0 or nm.util[d.kept] == 0:
                continue
            q = nm.lat.pos[d.kept] + self.origin
            m.points.append(Point(*q.tolist()))
            m.colors.append(ColorRGBA(0.1, 0.7, 0.3, 1.0) if d.utility > 0 else ColorRGBA(0.6, 0.6, 0.6, 0.6))
        self.cols_pub.publish(m)

    def status_tick(self, _):
        last = self.decisions[-1] if self.decisions else {}
        self.status_pub.publish(String(json.dumps(dict(
            name=self.name, decisions=len(self.decisions), done=self.done, reason=self.done_reason,
            explored=self.explored(), flown=round(self.flown, 1),
            seconds=round(time.time() - self.started, 1) if self.started else 0.0,
            fallbacks=sum(d['fallback'] for d in self.decisions), last_plan_time=last.get('plan_time'),
            utility=last.get('utility'), clouds=self.clouds,
            cloud_ms=round(1000 * self.cloud_time / max(1, self.clouds), 1), fetches=self.fetches,
            fetch_ms=round(1000 * self.fetch_time / max(1, self.fetches), 1)))))

    def save(self, why):
        if self.saved or not self.decisions:
            return
        self.saved = True
        d = expand(rospy.get_param('~run_dir', '~/mission_runs/ari3d_runs'))
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, time.strftime('%Y%m%d_%H%M%S') + '_%s.json' % (self.name or 'run'))
        np.savez_compressed(f[:-5] + '_map.npz', map=self.map.map, frontier=self.map.frontier, dead=self.map.dead,
                            origin=self.origin, res=self.res, start=self.map.start,
                            truth_cells=self.truth_idx if self.truth is not None else np.zeros((0, 3), int))
        json.dump(dict(name=self.name, why=why, done=self.done, reason=self.done_reason, checkpoint=self.checkpoint,
                       training_dir=self.training_dir, leftover_m=P.LEFTOVER_M, fallback=self.fallback,
                       stall_decisions=self.stall_decisions,
                       local_refresh=self.local_refresh, trim_padding=self.trim_padding,
                       map_service=self.map_srv or None, clearance=P.CLEARANCE_3D, node_resolution=P.NODE_RESOLUTION,
                       explored=self.explored(), flown=round(self.flown, 1),
                       seconds=round(time.time() - self.started, 1) if self.started else None,
                       decisions=self.decisions), open(f, 'w'), indent=1)
        rospy.loginfo('[ari3d] run record: %s' % f)


def fallback_action(agent, current_edge, k):
    """check_env3d.py's --fallback: when no neighbouring column has utility, or the policy's choice is the stop it
    came from, the first hop of the route to the greedy explorer's target (most utility per metre of route).
    Returns the action index to use instead of k, or None to keep k."""
    u = np.asarray(agent.utility, float)
    if u.sum() <= 0:
        return None
    edges = [int(current_edge[0, i, 0].item()) for i in range(current_edge.shape[1])]
    nbrs = [j for j in agent.neighbor_indices if j != agent.current_index]
    hist = agent.fallback_hist
    back = len(hist) >= 1 and tuple(agent.node_coords[edges[k]]) == hist[-1]
    if any(u[j] > 0 for j in nbrs) and not back:
        return None
    nm = agent.node_manager
    kept = [nm.nodes_dict.find(c.tolist()).data.kept for c in agent.node_coords]
    d = nm.dist[kept]
    score = np.where(u > 0, u / (d + P.NODE_RESOLUTION), -1)
    score[agent.current_index] = -1
    v = kept[int(np.argmax(score))]
    hops = []
    while v != nm.here and v >= 0:
        hops.append(v)
        v = nm.pred[v]
    here_col = nm.lat.col[nm.here]
    first = next((h for h in reversed(hops) if nm.lat.col[h] != here_col), None)
    if first is None:
        return None
    col = nm.lat.col[first]
    for i, j in enumerate(edges):
        if j in nbrs:
            kk = nm.nodes_dict.find(agent.node_coords[j].tolist()).data.kept
            if kk >= 0 and nm.lat.col[kk] == col:
                return i
    return None


if __name__ == '__main__':
    rospy.init_node('ari3d_planner')
    Planner()
    rospy.spin()
