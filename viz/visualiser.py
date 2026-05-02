"""
viz/visualiser.py

Fixed two-window SLAM visualiser for Windows.

Windows requires matplotlib to run on the MAIN thread.
So the architecture is flipped vs the previous version:

  Main thread     → matplotlib 3D path window (FuncAnimation)
  Background thread → OpenCV camera feed window

The SLAM pipeline is also called from the background thread,
which feeds path points into a shared deque that the main
thread reads for plotting.

Dependencies: matplotlib opencv-python numpy  (no open3d needed)
"""

import cv2
import numpy as np
import threading
import time
import collections
import queue

import matplotlib
matplotlib.use('TkAgg')   # best for Windows; change to Qt5Agg if TkAgg missing

import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D          # noqa — registers 3D projection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from core.slam_pipeline import TrackingState


# ── OpenCV colours (BGR) ──────────────────────────────────────
CV_GREEN = (0,  210, 120)
CV_AMBER = (30, 180, 240)
CV_RED   = (50,  50, 220)
CV_DIM   = (80,  90, 100)
CV_WHITE = (210, 210, 210)


class Visualiser:
    """
    Main-thread matplotlib 3D path window.
    Background-thread OpenCV camera window.

    Usage (called from run_slam.py):
        vis = Visualiser(cam_w, cam_h)

        # Hand control to visualiser — this blocks until user quits
        vis.run(slam, cam)
    """

    MAX_PATH = 5000   # deque cap — keeps memory bounded

    def __init__(self, cam_w: int = 640, cam_h: int = 480):
        self.cam_w = cam_w
        self.cam_h = cam_h

        # ── Shared state between threads ───────────────────────
        self._lock       = threading.Lock()
        self._path_pts   = collections.deque(maxlen=self.MAX_PATH)
        self._slam_state = {          # latest slam state dict for overlay
            'state':        TrackingState.INIT,
            'position':     [0, 0, 0],
            'n_features':   0,
            'n_matches':    0,
            'fps':          0.0,
            'total_dist':   0.0,
            'n_keyframes':  0,
            'n_map_points': 0,
        }
        self._matched_pts1 = None
        self._matched_pts2 = None
        self._kps          = []
        self._quit         = False     # set True to stop everything
        self._do_reset     = False
        self._do_save      = False

        # ── Matplotlib objects (main thread) ───────────────────
        self._fig           = None
        self._ax            = None
        self._path_line     = None
        self._curr_dot      = None
        self._title_txt     = None
        self._stats_txt     = None
        self._grad_coll     = None
        self._grad_n        = 0        # n when gradient was last drawn

    # ─────────────────────────────────────────────────────────
    # MAIN ENTRY POINT
    # Called from run_slam.py — blocks until user quits
    # ─────────────────────────────────────────────────────────

    def run(self, slam, cam):
        """
        Start the background SLAM+camera thread, then hand
        the main thread to matplotlib (required on Windows).

        Args:
            slam : SLAMPipeline instance
            cam  : CameraSource instance (already opened)
        """
        # Start background thread: SLAM processing + OpenCV window
        bg = threading.Thread(
            target=self._slam_camera_thread,
            args=(slam, cam),
            daemon=True,
        )
        bg.start()

        # Main thread: build and show matplotlib window
        self._build_mpl_window()

        # plt.show() blocks here until window is closed
        plt.show()

        # When matplotlib window closes, signal background to stop
        self._quit = True
        bg.join(timeout=3.0)

        # Save map on exit
        if slam.map.n_keyframes > 0:
            slam.save_map()

        cv2.destroyAllWindows()

    # ─────────────────────────────────────────────────────────
    # BACKGROUND THREAD — SLAM + OpenCV camera window
    # ─────────────────────────────────────────────────────────

    def _slam_camera_thread(self, slam, cam):
        """
        Runs on background thread.
        Reads camera frames, runs SLAM, pushes path points,
        draws OpenCV camera window.
        """
        cv2.namedWindow('SLAM -- Camera Feed', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('SLAM -- Camera Feed', self.cam_w, self.cam_h)

        while not self._quit:
            ok, frame = cam.read()
            if not ok:
                time.sleep(0.05)
                continue

            # ── SLAM step ──────────────────────────────────────
            state_dict = slam.process_frame(frame)

            # ── Pull keypoints for overlay ─────────────────────
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            kps  = slam.extractor.orb.detect(gray, None)

            # ── Push path point ────────────────────────────────
            pos   = state_dict.get('position', None)
            state = state_dict['state']

            if pos is not None and state == TrackingState.TRACKING:
                with self._lock:
                    if (not self._path_pts or
                            np.linalg.norm(
                                np.array(pos) - np.array(self._path_pts[-1])
                            ) > 0.008):
                        self._path_pts.append(
                            (float(pos[0]), float(pos[1]), float(pos[2]))
                        )

            # ── Update shared state ────────────────────────────
            with self._lock:
                self._slam_state   = state_dict
                self._kps          = kps
                self._matched_pts1 = slam.last_matched_pts1
                self._matched_pts2 = slam.last_matched_pts2

            # ── Handle key commands from OpenCV window ─────────
            cam_img = self._draw_camera(frame, state_dict, kps,
                                        slam.last_matched_pts1,
                                        slam.last_matched_pts2)
            cv2.imshow('SLAM -- Camera Feed', cam_img)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q'), 27):
                self._quit = True
                plt.close('all')       # close matplotlib from bg thread
                break
            elif key in (ord('r'), ord('R')):
                slam.reset()
                with self._lock:
                    self._path_pts.clear()
            elif key in (ord('s'), ord('S')):
                slam.save_map()

    # ─────────────────────────────────────────────────────────
    # MATPLOTLIB WINDOW (main thread)
    # ─────────────────────────────────────────────────────────

    def _build_mpl_window(self):
        """Build the matplotlib 3D figure on the main thread."""

        self._fig = plt.figure(
            figsize   = (9, 7),
            facecolor = '#080C12',
            num       = 'SLAM -- 3D Path Trace',
        )

        self._ax = self._fig.add_subplot(111, projection='3d')
        ax = self._ax

        # ── Dark theme ─────────────────────────────────────────
        ax.set_facecolor('#080C12')
        self._fig.patch.set_facecolor('#080C12')
        ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.set_edgecolor('#1C2840')
        ax.grid(True, color='#1C2840', linewidth=0.5, linestyle='--')
        ax.tick_params(colors='#445566', labelsize=7)

        # Axis labels
        ax.set_xlabel('X', color='#CC3344', fontsize=9, labelpad=6)
        ax.set_ylabel('Z', color='#3388CC', fontsize=9, labelpad=6)
        ax.set_zlabel('Y', color='#33CC66', fontsize=9, labelpad=6)

        # ── Static: origin ─────────────────────────────────────
        ax.scatter([0], [0], [0], c='white', s=60, zorder=5)
        ax.text(0, 0, 0.05, '  START', color='#AABBCC', fontsize=7)

        L = 0.25
        ax.quiver(0,0,0, L,0,0, color='#CC3344', linewidth=1.5,
                  arrow_length_ratio=0.3)
        ax.quiver(0,0,0, 0,L,0, color='#3388CC', linewidth=1.5,
                  arrow_length_ratio=0.3)
        ax.quiver(0,0,0, 0,0,L, color='#33CC66', linewidth=1.5,
                  arrow_length_ratio=0.3)

        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)

        # ── Dynamic: path line ────────────────────────────────
        self._path_line, = ax.plot(
            [], [], [],
            color='#00CC66', linewidth=2.0, alpha=0.9, zorder=3,
        )

        # Current position dot (amber)
        self._curr_dot = ax.scatter(
            [0], [0], [0],
            c='#FFCC00', s=90, zorder=6, depthshade=False,
        )

        # Status texts
        self._title_txt = ax.text2D(
            0.02, 0.97,
            'Waiting for SLAM to initialise...\n'
            'Point camera at a textured surface and move SIDEWAYS slowly.',
            transform=ax.transAxes,
            color='#778899', fontsize=8, fontfamily='monospace', va='top',
        )
        self._stats_txt = ax.text2D(
            0.02, 0.03, '',
            transform=ax.transAxes,
            color='#445566', fontsize=7, fontfamily='monospace', va='bottom',
        )

        plt.tight_layout(pad=1.5)

        # ── FuncAnimation — ticks every 50ms on main thread ───
        self._anim = animation.FuncAnimation(
            self._fig,
            self._update_plot,
            interval         = 50,
            blit             = False,
            cache_frame_data = False,
        )

    def _update_plot(self, _frame):
        """Called by FuncAnimation every 50ms on the main thread."""

        with self._lock:
            pts_snap   = list(self._path_pts)
            state_snap = dict(self._slam_state)

        n = len(pts_snap)

        if n < 2:
            state = state_snap.get('state', TrackingState.INIT)
            kf    = state_snap.get('n_keyframes', 0)
            mp    = state_snap.get('n_map_points', 0)
            feat  = state_snap.get('n_features', 0)
            self._title_txt.set_text(
                f'STATE: {state.value}   KF:{kf}  MPs:{mp}  FEAT:{feat}\n'
                f'Move camera SIDEWAYS slowly over a textured surface...'
            )
            return

        pts = np.array(pts_snap, dtype=np.float64)
        xs, ys, zs = pts[:, 0], pts[:, 1], pts[:, 2]

        # ── Update simple path line (every frame) ─────────────
        # axes: plot-X=SLAM-X, plot-Y=SLAM-Z(depth), plot-Z=SLAM-Y(up)
        self._path_line.set_data_3d(xs, zs, ys)

        # ── Gradient colour collection (every 20 new pts) ─────
        if n - self._grad_n >= 20:
            self._redraw_gradient(xs, zs, ys)
            self._grad_n = n

        # ── Move current position dot ─────────────────────────
        self._curr_dot._offsets3d = (
            np.array([xs[-1]]),
            np.array([zs[-1]]),
            np.array([ys[-1]]),
        )

        # ── Expand axis limits to fit path ────────────────────
        pad = 0.4
        self._ax.set_xlim(xs.min()-pad, xs.max()+pad)
        self._ax.set_ylim(zs.min()-pad, zs.max()+pad)
        self._ax.set_zlim(ys.min()-pad, ys.max()+pad)

        # ── Status texts ──────────────────────────────────────
        diffs = np.diff(pts, axis=0)
        dist  = float(np.sum(np.linalg.norm(diffs, axis=1)))
        kf    = state_snap.get('n_keyframes',  0)
        mp    = state_snap.get('n_map_points', 0)
        fps   = state_snap.get('fps', 0)
        state = state_snap.get('state', TrackingState.TRACKING)

        self._title_txt.set_text(
            f'STATE: {state.value}   KF:{kf}   MPs:{mp}   '
            f'PATH PTS:{n}   DIST:{dist:.2f}u   FPS:{fps:.0f}'
        )
        self._stats_txt.set_text(
            f'X:{xs[-1]:+.3f}   Y:{ys[-1]:+.3f}   Z:{zs[-1]:+.3f}'
        )

    def _redraw_gradient(self, xs, zs, ys):
        """Replace path with a blue→green gradient Line3DCollection."""
        if self._grad_coll is not None:
            try:
                self._grad_coll.remove()
            except Exception:
                pass
            self._grad_coll = None

        n = len(xs)
        if n < 2:
            return

        pts  = np.column_stack([xs, zs, ys])          # [N,3]
        segs = [pts[i:i+2] for i in range(n-1)]       # line segments

        t    = np.linspace(0, 1, n-1)
        cols = np.zeros((n-1, 4))
        cols[:, 0] = 0.10                              # R constant low
        cols[:, 1] = 0.35 + 0.55 * t                  # G: 0.35→0.90
        cols[:, 2] = 0.70 - 0.55 * t                  # B: 0.70→0.15
        cols[:, 3] = 0.70 + 0.30 * t                  # alpha

        coll = Line3DCollection(segs, colors=cols, linewidths=2.2)
        self._grad_coll = self._ax.add_collection3d(coll)

        # Hide the simple line — gradient replaces it
        self._path_line.set_visible(False)

    # ─────────────────────────────────────────────────────────
    # CAMERA OVERLAY (drawn in background thread)
    # ─────────────────────────────────────────────────────────

    def _draw_camera(self, frame, slam_state, kps, pts1, pts2):
        """Minimal HUD on the camera feed."""
        panel = cv2.resize(frame, (self.cam_w, self.cam_h))
        panel = (panel * 0.72).astype(np.uint8)

        state = slam_state.get('state', TrackingState.INIT)
        pos   = slam_state.get('position', [0, 0, 0])
        fps   = slam_state.get('fps', 0)
        feats = slam_state.get('n_features', 0)
        kf    = slam_state.get('n_keyframes', 0)
        mp    = slam_state.get('n_map_points', 0)

        # Flow vectors
        if pts1 is not None and pts2 is not None:
            for p1, p2 in zip(pts1, pts2):
                x1,y1 = int(p1[0]), int(p1[1])
                x2,y2 = int(p2[0]), int(p2[1])
                mag = np.hypot(x2-x1, y2-y1)
                g = max(0,   int(200 - mag*10))
                r = min(220, int(mag*18))
                cv2.line(panel, (x1,y1), (x2,y2), (0,g,r), 1, cv2.LINE_AA)

        # ORB keypoints
        for kp in (kps or []):
            x, y = int(kp.pt[0]), int(kp.pt[1])
            cv2.circle(panel, (x,y), 2, CV_GREEN, -1, cv2.LINE_AA)

        # State badge
        col = {
            TrackingState.TRACKING: CV_GREEN,
            TrackingState.LOST:     CV_RED,
            TrackingState.INIT:     CV_AMBER,
            TrackingState.RELOC:    CV_AMBER,
        }.get(state, CV_WHITE)
        badge = f'  {state.value}  '
        cv2.rectangle(panel, (6,6), (6+len(badge)*8, 26), (0,0,0), -1)
        cv2.putText(panel, badge, (8,21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)

        # Corner brackets
        self._brackets(panel, 12, CV_GREEN)

        # Bottom bar
        n_pts = len(self._path_pts)
        dist  = slam_state.get('total_dist', 0.0)
        info  = (f'  FPS:{fps:.0f}  FEAT:{feats}  KF:{kf}  MP:{mp}  '
                 f'PTS:{n_pts}  DIST:{dist:.2f}u  '
                 f'X:{pos[0]:+.2f} Y:{pos[1]:+.2f} Z:{pos[2]:+.2f}')
        cv2.rectangle(panel, (0, self.cam_h-22),
                      (self.cam_w, self.cam_h), (0,0,0), -1)
        cv2.putText(panel, info, (4, self.cam_h-7),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, CV_DIM, 1, cv2.LINE_AA)

        # Key hints
        cv2.putText(panel, 'Q:quit  R:reset  S:save',
                    (self.cam_w-158, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.30, CV_DIM, 1)

        # Initialisation hint when not tracking
        if state != TrackingState.TRACKING:
            hint = 'Point at textured surface and move SIDEWAYS slowly'
            tw   = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
            cx   = (self.cam_w - tw) // 2
            cv2.putText(panel, hint, (cx, self.cam_h//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, CV_AMBER, 1, cv2.LINE_AA)

        return panel

    @staticmethod
    def _brackets(img, m, col, L=12):
        H, W = img.shape[:2]
        for cx, cy, dx, dy in [
            (m,   m,    1,  1),
            (W-m, m,   -1,  1),
            (W-m, H-m, -1, -1),
            (m,   H-m,  1, -1),
        ]:
            cv2.line(img, (cx,cy), (cx+dx*L, cy), col, 1, cv2.LINE_AA)
            cv2.line(img, (cx,cy), (cx, cy+dy*L), col, 1, cv2.LINE_AA)

    # Stub for API compatibility
    def update_map_scale(self, delta):
        pass