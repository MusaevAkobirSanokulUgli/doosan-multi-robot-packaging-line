"""Native Kit panels using Isaac Sim 4.5's omni.ui 2.26.5 (tests/test_image.py)."""

import omni.ui as ui


class Surface:
    def __init__(self, title, x, y, w, h):
        flags = (
            ui.WINDOW_FLAGS_NO_RESIZE
            | ui.WINDOW_FLAGS_NO_MOVE
            | ui.WINDOW_FLAGS_NO_SCROLLBAR
            | ui.WINDOW_FLAGS_NO_TITLE_BAR
            | ui.WINDOW_FLAGS_NO_SAVED_SETTINGS
            | ui.WINDOW_FLAGS_NO_DOCKING
        )
        self.win = ui.Window(
            title,
            width=w,
            height=h,
            flags=flags,
            padding_x=0,
            padding_y=0,
            raster_policy=ui.RasterPolicy.NEVER,
        )
        self.win.position_x = x
        self.win.position_y = y
        self.provider = ui.ByteImageProvider()
        with self.win.frame:
            self.widget = ui.ImageWithProvider(
                self.provider,
                fill_policy=ui.IwpFillPolicy.IWP_STRETCH,
                pixel_aligned=True,
            )

    def set(self, im):
        self.provider.set_bytes_data(
            bytearray(im.convert("RGBA").tobytes()), list(im.size)
        )

    def close(self):
        self.win.visible = False
        self.win.destroy()


def panels():
    return Surface("23 / Perception", 1085, 26, 472, 896), Surface(
        "23 / Sensors", 4, 635, 1077, 287
    )
