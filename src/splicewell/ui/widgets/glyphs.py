"""Line icons the parameter widgets use, added to the shared set."""

from ..icons import ICONS

for _name, _path in {
    "chevron_down": "M 5.5 8 L 10 12.5 L 14.5 8",
    "chevron_right": "M 8 5.5 L 12.5 10 L 8 14.5",
    "copy": "M 7.5 7.5 L 16 7.5 L 16 16 L 7.5 16 Z M 12.5 4 L 4 4 L 4 12.5",
    "eyedropper": "M 4 16 L 5 12.5 L 11.5 6 L 14 8.5 L 7.5 15 Z M 10.5 5 L 15 9.5 M 13 7 L 15.5 4.5",
    "folder": "M 3.5 5.5 L 8 5.5 L 9.5 7.5 L 16.5 7.5 L 16.5 15 L 3.5 15 Z",
    "link": "M 8.5 11.5 L 11.5 8.5 M 9.5 6.5 L 11.5 4.5 C 13 3 17 7 15.5 8.5 L 13.5 10.5 M 10.5 13.5 L 8.5 15.5 C 7 17 3 13 4.5 11.5 L 6.5 9.5",
    "unlink": "M 9.5 6.5 L 11.5 4.5 C 13 3 17 7 15.5 8.5 L 13.5 10.5 M 10.5 13.5 L 8.5 15.5 C 7 17 3 13 4.5 11.5 L 6.5 9.5 M 4.5 4.5 L 15.5 15.5",
    "more": "F O 4.8 10 1.5 O 10 10 1.5 O 15.2 10 1.5",
    "paste": "M 7.5 5 L 5 5 L 5 16.5 L 15 16.5 L 15 5 L 12.5 5 M 7.5 3.5 L 12.5 3.5 L 12.5 6.5 L 7.5 6.5 Z",
    "reset": "M 5 6 L 5 9.5 L 8.5 9.5 M 5.3 9.3 C 6.5 5.5 11.5 4.3 14.2 7.3 C 17 10.5 15 15.5 10.5 15.8 C 8.5 15.9 7 15 6 13.8",
    "trash": "M 4.5 6 L 15.5 6 M 8 6 L 8 4 L 12 4 L 12 6 M 6 6 L 6.7 16 L 13.3 16 L 14 6",
    "flip_h": "M 10 3.5 L 10 16.5 M 7.5 6 L 7.5 14 L 3 14 Z M 12.5 6 L 12.5 14 L 17 14 Z",
    "flip_v": "M 3.5 10 L 16.5 10 M 6 7.5 L 14 7.5 L 14 3 Z M 6 12.5 L 14 12.5 L 14 17 Z",
}.items():
    ICONS.setdefault(_name, _path)
