"""MuJoCo desktop rendering and input on one GLFW thread."""
import time
import glfw
import mujoco as mj


def show(env, actions, tick, camera, *, play=False, seconds=None):
    if not glfw.init():
        raise RuntimeError('GLFW could not connect to a desktop display. Use --headless on a server.')
    window = glfw.create_window(1100, 800, 'K1 water pouring | SPACE: play/pause | ESC: close', None, None)
    if window is None:
        raise RuntimeError('Could not create the MuJoCo OpenGL window.')
    glfw.make_context_current(window)
    glfw.swap_interval(1)
    scene = mj.MjvScene(env.model, maxgeom=10000)
    context = mj.MjrContext(env.model, mj.mjtFontScale.mjFONTSCALE_150)
    options = mj.MjvOption()
    playing = [play]
    cursor = [*glfw.get_cursor_pos(window)]

    def keyboard(win, key, scancode, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            playing[0] = not playing[0]
        elif key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)

    def move(win, x, y):
        dx, dy = x - cursor[0], y - cursor[1]
        cursor[:] = [x, y]
        left = glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
        right = glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
        middle = glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS
        if not (left or right or middle):
            return
        shift = glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS or glfw.get_key(win, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
        if right:
            action = mj.mjtMouse.mjMOUSE_MOVE_H if shift else mj.mjtMouse.mjMOUSE_MOVE_V
        elif left:
            action = mj.mjtMouse.mjMOUSE_ROTATE_H if shift else mj.mjtMouse.mjMOUSE_ROTATE_V
        else:
            action = mj.mjtMouse.mjMOUSE_ZOOM
        height = max(1, glfw.get_window_size(win)[1])
        mj.mjv_moveCamera(env.model, action, dx / height, dy / height, scene, camera)

    def scroll(win, x, y):
        mj.mjv_moveCamera(env.model, mj.mjtMouse.mjMOUSE_ZOOM, 0, -.05 * y, scene, camera)

    glfw.set_key_callback(window, keyboard)
    glfw.set_cursor_pos_callback(window, move)
    glfw.set_scroll_callback(window, scroll)
    start = time.monotonic()
    print('MuJoCo window opened. SPACE: play/pause; mouse: move camera; ESC: close.', flush=True)
    try:
        while not glfw.window_should_close(window):
            frame_start = time.monotonic()
            if seconds is not None and frame_start - start >= seconds:
                break
            if playing[0] and tick < len(actions):
                for _ in range(min(4, len(actions) - tick)):
                    env.step(actions[tick])
                    tick += 1
                if tick == len(actions):
                    playing[0] = False
                    print('Replay completed; caught_ml=', env.caught, flush=True)
            # Head-camera captures use their own context; restore this window before drawing.
            glfw.make_context_current(window)
            width, height = glfw.get_framebuffer_size(window)
            mj.mjv_updateScene(env.model, env.data, options, None, camera, mj.mjtCatBit.mjCAT_ALL, scene)
            try:
                mj.mjr_uploadMesh(env.model, context, env.model.mesh('surface_buffer').id)
            except KeyError:
                pass
            mj.mjr_render(mj.MjrRect(0, 0, width, height), scene, context)
            glfw.swap_buffers(window)
            glfw.poll_events()
            time.sleep(max(0, .04 - (time.monotonic() - frame_start)))
    finally:
        glfw.make_context_current(window)
        context.free()
        glfw.destroy_window(window)
