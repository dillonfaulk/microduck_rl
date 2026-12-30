"""Clean shutdown for mujoco.viewer.launch_passive windows (2026-12-30).

launch_passive renders in a DAEMON thread and registers glfw.terminate with atexit. Leaving the `with` block only
ASKS that thread to close; the script then exits at once, Python does not wait for daemon threads, and atexit's
glfw.terminate can run before the viewer thread has destroyed its window. The thread's last GLFW call then hits an
uninitialized library: "GLFWError: (65537) b'The GLFW library is not initialized'" (harmless, but noisy, and only on
some runs -- it is a race).

Call wait_viewer_closed() right after the `with mujoco.viewer.launch_passive(...)` block: it closes the viewer (if
still open) and joins the viewer's render thread, so GLFW shuts down after the window is gone.
"""
import threading


def wait_viewer_closed(viewer=None, timeout=5.0):
    if viewer is not None:
        viewer.close()
    for t in threading.enumerate():
        if t is threading.current_thread() or not t.daemon:
            continue
        target = getattr(t, "_target", None)
        if target is not None and getattr(target, "__name__", "") == "_launch_internal":   # mujoco.viewer's render thread
            t.join(timeout)
