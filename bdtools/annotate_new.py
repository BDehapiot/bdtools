#%% Imports -------------------------------------------------------------------

import numpy as np
from skimage import io
from pathlib import Path

# Napari
import napari
from napari.layers.labels.labels import Labels
from napari.utils.colormaps import DirectLabelColormap

# Qt
from qtpy.QtGui import QFont
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import (
    QPushButton, QLineEdit, QRadioButton, QGroupBox,
    QVBoxLayout, QHBoxLayout, QWidget, QLabel
    )

# Skimage
from skimage.measure import label
from skimage.segmentation import find_boundaries, expand_labels, flood_fill

#%% Comments ------------------------------------------------------------------

'''
Modes
- "semantic" : paint label values (categories if provided)
- "instance" : paint objects, labels are solved (1 label = 1 object) on save
- "classify" : click on segmented objects to assign them a category
               objects are read from existing masks (*_mask{obj_suffix}.tif)
               result is saved as *_mask{msk_suffix}.tif (category values)

Files
- images : *.tif / *.tiff files without "_mask" in their name
- masks  : <image name>_mask{msk_suffix}.tif

Sessions
- images are shuffled with a fixed seed (same order between sessions)
- existing masks are opened for editing
- the session starts on the first image without mask
- masks are saved automatically (image change, Enter, every 5 seconds)
  only when modified, so no empty masks are written for skipped images

Todo
- 3D (z-stack) annotation is supported but not optimized
'''

#%% Parameters ----------------------------------------------------------------

# Category colors (1, 2, 3, ...)
colors = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#46f0f0", "#f032e6", "#bcf60c", "#fabebe",
    ]

#%% Class : Annotate() --------------------------------------------------------

class Annotate:

    def __init__(
            self, train_path,
            mode="semantic",
            categories=None,
            msk_suffix="",
            obj_suffix="",
            randomize=True,
            seed=42,
            autosave=5,
            show=True,
            ):

        # Fetch
        self.train_path = Path(train_path)
        self.mode = mode
        self.categories = categories
        self.msk_suffix = msk_suffix
        self.obj_suffix = obj_suffix
        self.randomize = randomize
        self.seed = seed
        self.autosave = autosave
        self.show = show

        # Check
        if self.mode not in ("semantic", "instance", "classify"):
            raise ValueError(
                f"Invalid mode '{self.mode}', "
                "expected 'semantic', 'instance' or 'classify'"
                )
        if self.mode == "classify":
            if not self.categories:
                raise ValueError("mode 'classify' requires categories")
            if self.msk_suffix == self.obj_suffix:
                # Never overwrite the object masks
                self.msk_suffix = self.obj_suffix + "_classes"

        # Initialize
        self.idx = 0
        self.init_paths()
        self.init_viewer()
        self.idx = self.first_unannotated()
        self.open_image()

        # Timers
        self.next_brush_size_timer = QTimer()
        self.next_brush_size_timer.timeout.connect(self.next_brush_size)
        self.prev_brush_size_timer = QTimer()
        self.prev_brush_size_timer.timeout.connect(self.prev_brush_size)
        self.autosave_timer = QTimer()
        self.autosave_timer.timeout.connect(self.save_mask_if_modified)
        if self.autosave:
            self.autosave_timer.start(int(self.autosave * 1000))

#%% Initialize ----------------------------------------------------------------

    def init_paths(self):
        self.img_paths = sorted(
            path for path in self.train_path.iterdir()
            if path.is_file()
            and path.suffix.lower() in (".tif", ".tiff")
            and "_mask" not in path.stem
            )
        if not self.img_paths:
            raise FileNotFoundError(f"No .tif images in {self.train_path}")
        if self.randomize:
            rng = np.random.default_rng(self.seed)
            permutation = rng.permutation(len(self.img_paths))
            self.img_paths = [self.img_paths[i] for i in permutation]
        self.update_msk_paths()

    def update_msk_paths(self):
        self.msk_paths = [
            path.with_name(f"{path.stem}_mask{self.msk_suffix}.tif")
            for path in self.img_paths
            ]
        self.obj_paths = [
            path.with_name(f"{path.stem}_mask{self.obj_suffix}.tif")
            for path in self.img_paths
            ]

    def update_msk_suffix(self):
        msk_suffix = self.line_msk_suffix.text()
        if msk_suffix == self.msk_suffix:
            return
        if self.mode == "classify" and msk_suffix == self.obj_suffix:
            self.line_msk_suffix.setText(self.msk_suffix)
            return
        self.save_mask_if_modified()
        self.msk_suffix = msk_suffix
        self.update_msk_paths()
        self.open_image()

    def first_unannotated(self):
        for i, msk_path in enumerate(self.msk_paths):
            if not msk_path.exists():
                return i
        return 0

    def init_viewer(self):

        # Setup viewer
        self.viewer = napari.Viewer(show=self.show)
        self.viewer.add_image(np.zeros((2, 2)), name="image")
        if self.mode == "classify":
            self.viewer.add_labels(
                np.zeros((2, 2), dtype="int32"), name="objects")
            self.viewer.layers["objects"].contour = 1
            self.viewer.layers["objects"].editable = False
        self.viewer.add_labels(np.zeros((2, 2), dtype="int32"), name="mask")
        self.viewer.layers["mask"].brush_size = 20
        self.viewer.layers["mask"].mode = "paint"
        if self.categories:
            self.viewer.layers["mask"].colormap = DirectLabelColormap(
                color_dict={
                    None : "transparent", 0 : "transparent",
                    **{i + 1 : colors[i % len(colors)]
                       for i in range(len(self.categories))},
                    })
        if self.mode == "classify":
            self.viewer.layers["mask"].opacity = 0.5
            self.viewer.layers["mask"].mode = "pan_zoom"
        self.viewer.layers.selection.active = self.viewer.layers["mask"]

        # Create "Actions" menu
        self.act_group_box = QGroupBox("Actions")
        act_group_layout = QVBoxLayout()
        self.btn_next_image = QPushButton("Next Image")
        self.btn_prev_image = QPushButton("Previous Image")
        self.btn_next_todo = QPushButton("Next Unannotated Image")
        self.btn_save_mask = QPushButton("Save Mask")
        act_group_layout.addWidget(self.btn_next_image)
        act_group_layout.addWidget(self.btn_prev_image)
        act_group_layout.addWidget(self.btn_next_todo)
        act_group_layout.addWidget(self.btn_save_mask)
        self.act_group_box.setLayout(act_group_layout)
        self.btn_next_image.clicked.connect(self.next_image)
        self.btn_prev_image.clicked.connect(self.prev_image)
        self.btn_next_todo.clicked.connect(self.next_todo)
        self.btn_save_mask.clicked.connect(self.save_mask)

        # Create "Segmentation" menu
        self.seg_group_box = QGroupBox("Segmentation")
        seg_group_layout = QHBoxLayout()
        self.rad_semantic = QRadioButton("Semantic")
        self.rad_instance = QRadioButton("Instance")
        self.rad_classify = QRadioButton("Classify")
        self.rad_semantic.setChecked(self.mode == "semantic")
        self.rad_instance.setChecked(self.mode == "instance")
        self.rad_classify.setChecked(self.mode == "classify")
        self.rad_classify.setEnabled(self.mode == "classify")
        if self.mode == "classify":
            self.rad_semantic.setEnabled(False)
            self.rad_instance.setEnabled(False)
        seg_group_layout.addWidget(self.rad_semantic)
        seg_group_layout.addWidget(self.rad_instance)
        seg_group_layout.addWidget(self.rad_classify)
        self.seg_group_box.setLayout(seg_group_layout)

        # Create "Options" menu
        self.opt_group_box = QGroupBox("Options")
        opt_group_layout = QVBoxLayout()
        self.line_msk_suffix_label = QLabel("Mask Suffix :")
        self.line_msk_suffix = QLineEdit(self.msk_suffix)
        opt_group_layout.addWidget(self.line_msk_suffix_label)
        opt_group_layout.addWidget(self.line_msk_suffix)
        self.opt_group_box.setLayout(opt_group_layout)
        self.line_msk_suffix.editingFinished.connect(self.update_msk_suffix)

        # Create texts
        self.info_image = QLabel()
        self.info_image.setFont(QFont("Consolas"))
        self.info_categories = QLabel()
        self.info_categories.setFont(QFont("Consolas"))
        self.info_stats = QLabel()
        self.info_stats.setFont(QFont("Consolas"))
        self.info_short = QLabel()
        self.info_short.setFont(QFont("Consolas"))

        # Create layout
        self.layout = QVBoxLayout()
        self.layout.addWidget(self.act_group_box)
        self.layout.addWidget(self.seg_group_box)
        self.layout.addWidget(self.opt_group_box)
        self.layout.addSpacing(10)
        self.layout.addWidget(self.info_image)
        if self.categories:
            self.layout.addSpacing(10)
            self.layout.addWidget(self.info_categories)
        self.layout.addSpacing(10)
        self.layout.addWidget(self.info_stats)
        self.layout.addSpacing(10)
        self.layout.addWidget(self.info_short)
        self.layout.addStretch()

        # Create widget
        self.widget = QWidget()
        self.widget.setLayout(self.layout)
        self.viewer.window.add_dock_widget(
            self.widget, area="right", name="Painter")

#%% Shortcuts -----------------------------------------------------------------

        # Viewer

        @self.viewer.bind_key("PageDown", overwrite=True)
        def previous_image_key(viewer):
            self.prev_image()

        @self.viewer.bind_key("PageUp", overwrite=True)
        def next_image_key(viewer):
            self.next_image()

        @Labels.bind_key("Enter", overwrite=True)
        def save_mask_key(layer):
            self.save_mask()

        @self.viewer.bind_key("0", overwrite=True)
        def pan_switch_key0(viewer):
            self.pan()
            yield
            self.default_mode()

        @self.viewer.bind_key("Space", overwrite=True)
        def pan_switch_key1(viewer):
            self.pan()
            yield
            self.default_mode()

        @self.viewer.bind_key("End", overwrite=True)
        def hide_labels_key(viewer):
            self.hide_labels()
            yield
            self.show_labels()

        @self.viewer.bind_key("Backspace", overwrite=True)
        def reset_view_key(viewer):
            self.reset_view()

        # Paint

        @self.viewer.bind_key("Down", overwrite=True)
        def prev_label_key(viewer):
            self.prev_label()

        @self.viewer.bind_key("Up", overwrite=True)
        def next_label_key(viewer):
            self.next_label()

        @self.viewer.bind_key("Right", overwrite=True)
        def next_brush_size_key(viewer):
            self.next_brush_size()
            self.next_brush_size_timer.start(30)
            yield
            self.next_brush_size_timer.stop()

        @self.viewer.bind_key("Left", overwrite=True)
        def prev_brush_size_key(viewer):
            self.prev_brush_size()
            self.prev_brush_size_timer.start(30)
            yield
            self.prev_brush_size_timer.stop()

        # Categories (1 to 9)

        if self.categories:
            for i in range(1, min(len(self.categories), 9) + 1):
                Labels.bind_key(
                    str(i),
                    lambda layer, i=i: self.select_label(i),
                    overwrite=True,
                    )

        @self.viewer.mouse_drag_callbacks.append
        def mouse_actions(viewer, event):

            # Classify : click (no drag) on an object
            if self.mode == "classify":
                pos0 = np.array(event.pos)
                yield
                while event.type == "mouse_move":
                    yield
                if np.linalg.norm(np.array(event.pos) - pos0) < 5:
                    if event.button == 1:
                        self.classify_object(event.position)
                    elif event.button == 2:
                        self.classify_object(event.position, remove=True)
                return

            # Paint : modifiers switch mode while the button is pressed
            if "Control" in event.modifiers and event.button == 1:
                self.fill()
            elif "Control" in event.modifiers and event.button == 2:
                self.erase()
                self.erase_label(event.position)
            elif "Shift" in event.modifiers:
                self.pick()
            elif event.button == 2:
                self.erase()
            else:
                return
            yield
            while event.type == "mouse_move":
                yield
            self.paint()

#%% Function(s) shortcuts -----------------------------------------------------

    # Viewer

    def prev_image(self):
        if self.idx > 0:
            self.save_mask_if_modified()
            self.idx -= 1
            self.open_image()

    def next_image(self):
        if self.idx < len(self.img_paths) - 1:
            self.save_mask_if_modified()
            self.idx += 1
            self.open_image()

    def next_todo(self):
        self.save_mask_if_modified()
        n = len(self.img_paths)
        for i in range(1, n + 1):
            idx = (self.idx + i) % n
            if not self.msk_paths[idx].exists():
                self.idx = idx
                self.open_image()
                return
        self.get_info_text(message="All images are annotated")

    def pan(self):
        self.viewer.layers["mask"].mode = "pan_zoom"

    def default_mode(self):
        if self.mode == "classify":
            self.pan()
        else:
            self.paint()

    def show_labels(self):
        self.viewer.layers["mask"].visible = True

    def hide_labels(self):
        self.viewer.layers["mask"].visible = False

    def reset_view(self):
        self.viewer.reset_view()

    # Paint

    def select_label(self, value):
        self.viewer.layers["mask"].selected_label = value
        self.get_info_text()

    def prev_label(self):
        if self.viewer.layers["mask"].selected_label > 1:
            self.select_label(self.viewer.layers["mask"].selected_label - 1)

    def next_label(self):
        value = self.viewer.layers["mask"].selected_label + 1
        if self.categories and value > len(self.categories):
            return
        self.select_label(value)

    def prev_brush_size(self):
        if self.viewer.layers["mask"].brush_size > 1:
            self.viewer.layers["mask"].brush_size -= 1

    def next_brush_size(self):
        self.viewer.layers["mask"].brush_size += 1

    def paint(self):
        self.viewer.layers["mask"].mode = "paint"

    def fill(self):
        self.viewer.layers["mask"].mode = "fill"

    def erase(self):
        self.viewer.layers["mask"].mode = "erase"

    def pick(self):
        self.viewer.layers["mask"].mode = "pick"

    def get_coords(self, position):
        layer = self.viewer.layers["mask"]
        coords = np.round(layer.world_to_data(position)).astype(int)
        if np.any(coords < 0) or np.any(coords >= layer.data.shape):
            return None
        return tuple(coords)

    def erase_label(self, position):
        coords = self.get_coords(position)
        if coords is None:
            return
        self.viewer.layers["mask"].data = flood_fill(
            self.viewer.layers["mask"].data, coords, 0)
        self.get_info_text()

    # Classify

    def classify_object(self, position, remove=False):
        coords = self.get_coords(position)
        if coords is None:
            return
        obj = self.viewer.layers["objects"].data
        lbl = obj[coords]
        if lbl == 0:
            return
        msk = self.viewer.layers["mask"].data
        msk[obj == lbl] = 0 if remove else (
            self.viewer.layers["mask"].selected_label)
        self.viewer.layers["mask"].data = msk
        self.get_info_text()

#%% Function(s) main ----------------------------------------------------------

    def next_free_label(self):
        if self.categories:
            if self.viewer.layers["mask"].selected_label > len(self.categories):
                self.viewer.layers["mask"].selected_label = 1
        else:
            self.viewer.layers["mask"].selected_label = int(
                np.max(self.viewer.layers["mask"].data)) + 1

    def load_image(self):
        img = io.imread(self.img_paths[self.idx])
        self.rgb = img.ndim == 3 and img.shape[-1] in (3, 4)
        shape = img.shape[:-1] if self.rgb else img.shape

        # Mask (existing or empty)
        msk_path = self.msk_paths[self.idx]
        if msk_path.exists():
            msk = io.imread(msk_path).astype("int32")
        else:
            msk = np.zeros(shape, dtype="int32")

        # Objects (classify)
        obj = None
        if self.mode == "classify":
            obj_path = self.obj_paths[self.idx]
            if obj_path.exists():
                obj = io.imread(obj_path)
                if obj.max() <= 1:
                    obj = label(obj > 0)
                obj = obj.astype("int32")
            else:
                obj = np.zeros(shape, dtype="int32")

        return img, msk, obj

    def open_image(self):
        img, msk, obj = self.load_image()
        self.msk_saved = msk.copy()

        # Image
        self.viewer.layers.remove("image")
        self.viewer.add_image(img, name="image", rgb=self.rgb)
        if not self.rgb:
            self.viewer.layers["image"].contrast_limits = (
                np.quantile(img, 0.001), np.quantile(img, 0.999))
            self.viewer.layers["image"].gamma = 0.66
        self.viewer.layers.move(self.viewer.layers.index("image"), 0)

        # Masks
        if obj is not None:
            self.viewer.layers["objects"].data = obj
        self.viewer.layers["mask"].data = msk
        self.viewer.layers.selection.active = self.viewer.layers["mask"]
        self.default_mode()
        self.next_free_label()
        self.get_info_text()
        self.reset_view()

    def solve_labels(self):
        msk = self.viewer.layers["mask"].data
        msk_obj = msk.copy()
        msk_obj[find_boundaries(msk) == 1] = 0
        msk_obj = label(msk_obj, connectivity=1)
        msk_obj = expand_labels(msk_obj)
        msk_obj[msk == 0] = 0
        self.viewer.layers["mask"].data = msk_obj

    def is_modified(self):
        return not np.array_equal(
            self.viewer.layers["mask"].data, self.msk_saved)

    def save_mask_if_modified(self):
        if self.is_modified():
            self.save_mask()

    def save_mask(self):
        if self.mode == "instance":
            self.solve_labels()
            self.next_free_label()
        msk = self.viewer.layers["mask"].data

        # Smallest dtype (uint8 overflows above 255 labels)
        if msk.max() <= 255:
            msk = msk.astype("uint8")
        elif msk.max() <= 65535:
            msk = msk.astype("uint16")
        else:
            msk = msk.astype("uint32")

        msk_path = self.msk_paths[self.idx]
        io.imsave(msk_path, msk, check_contrast=False)
        self.msk_saved = self.viewer.layers["mask"].data.copy()
        self.get_info_text(message="Mask saved")

#%% Function(s) info ----------------------------------------------------------

    def get_stats(self):
        msk = self.viewer.layers["mask"].data
        msk_obj = label((msk > 0) ^ find_boundaries(msk), connectivity=1)
        self.nObjects = int(msk_obj.max())
        self.nLabels = int(np.maximum(0, len(np.unique(msk)) - 1))
        self.minLabel = int(np.min(msk))
        self.maxLabel = int(np.max(msk))
        self.nAnnotated = sum(path.exists() for path in self.msk_paths)

        # Classify
        if self.mode == "classify":
            obj = self.viewer.layers["objects"].data
            ids = np.unique(obj[obj > 0])
            self.nObjects = len(ids)
            if len(ids):
                cats = np.zeros(int(obj.max()) + 1, dtype=int)
                np.maximum.at(cats, obj.ravel(), msk.ravel())
                cats = cats[ids]
            else:
                cats = np.zeros(0, dtype=int)
            self.nClassified = int(np.count_nonzero(cats))
            self.catCounts = [
                int(np.sum(cats == i + 1)) for i in range(len(self.categories))]

    def get_info_text(self, message=""):

        def shorten_filename(name, max_length=32):
            if len(name) > max_length:
                parts = name.split('_')
                if "mask" not in name:
                    return parts[0] + "..." + parts[-1]
                else:
                    return parts[0] + "..." + parts[-2] + "_" + parts[-1]
            else:
                return name

        def set_style(color, size, weight, decoration):
            return (
                " style='"
                f"color: {color};"
                f"font-size: {size}px;"
                f"font-weight: {weight};"
                f"text-decoration: {decoration};"
                "'"
                )

        self.get_stats()
        img_path = self.img_paths[self.idx]
        msk_path = self.msk_paths[self.idx]
        img_name = img_path.name
        if msk_path.exists():
            msk_name = msk_path.name
        else :
            msk_name = "None"
        img_name = shorten_filename(img_name, max_length=32)
        msk_name = shorten_filename(msk_name, max_length=32)

        font_size = 12
        # Set styles (Titles)
        style0 = set_style("White", font_size, "normal", "underline")
        # Set styles (Filenames)
        style1 = set_style("Khaki", font_size, "normal", "none")
        # Set styles (Legend)
        style2 = set_style("LightGray", font_size, "normal", "none")
        # Set styles (Values)
        style3 = set_style("LightSteelBlue", font_size, "normal", "none")
        # Set styles (Shortcuts)
        style4 = set_style("BurlyWood", font_size, "normal", "none")
        # Set styles (Message)
        style5 = set_style("LightGreen", font_size, "normal", "none")
        spacer = "&nbsp;"

        self.info_image.setText(
            f"<p{style0}>Image/Mask<br><br>"
            f"<span{style2}>- Image {spacer * 2}:</span>"
            f"<span{style3}> {self.idx + 1}/{len(self.img_paths)}</span><br>"
            f"<span{style2}>- Done  {spacer * 2}:</span>"
            f"<span{style3}> {self.nAnnotated}/{len(self.img_paths)}</span>"
            f"<br><br>"
            f"<span{style1}>{img_name}</span><br>"
            f"<span{style1}>{msk_name}</span><br>"
            f"<span{style5}>{message}</span>"
            )

        if self.categories:
            selected = self.viewer.layers["mask"].selected_label
            lines = []
            for i, name in enumerate(self.categories):
                color = colors[i % len(colors)]
                arrow = "&#9654;" if i + 1 == selected else spacer
                count = (
                    f" ({self.catCounts[i]})"
                    if self.mode == "classify" else ""
                    )
                lines.append(
                    f"<span{style4}>{arrow} {i + 1}</span> "
                    f"<span style='color: {color}; font-size: {font_size}px;'>"
                    f"&#9632; {name}</span>"
                    f"<span{style3}>{count}</span>"
                    )
            self.info_categories.setText(
                f"<p{style0}>Categories<br><br>" + "<br>".join(lines))

        if self.mode == "classify":
            self.info_stats.setText(
                f"<p{style0}>Statistics<br><br>"
                f"<span{style2}>- n of Object(s)  {spacer * 1}:</span>"
                f"<span{style3}> {self.nObjects}</span><br>"
                f"<span{style2}>- n Classified    {spacer * 4}:</span>"
                f"<span{style3}> {self.nClassified}</span>"
                )
        else:
            self.info_stats.setText(
                f"<p{style0}>Statistics<br><br>"
                f"<span{style2}>- n of Object(s)  {spacer * 1}:</span>"
                f"<span{style3}> {self.nObjects}</span><br>"
                f"<span{style2}>- n of Label(s)   {spacer * 2}:</span>"
                f"<span{style3}> {self.nLabels}</span><br>"
                f"<span{style2}>- min/max Label   {spacer * 2}:</span>"
                f"<span{style3}> {self.minLabel}/{self.maxLabel}</span>"
                )

        shortcuts = (
            f"<p{style0}>Shortcuts<br><br>"
            f"<span{style2}>- Save Mask       {spacer * 6}:</span>"
            f"<span{style4}> Enter (+ autosave)</span><br>"
            f"<span{style2}>- Reset View      {spacer * 5}:</span>"
            f"<span{style4}> Backspace</span><br>"
            f"<span{style2}>- Pan Image       {spacer * 6}:</span>"
            f"<span{style4}> Spacebar</span><br>"
            f"<span{style2}>- Hide Labels     {spacer * 4}:</span>"
            f"<span{style4}> End</span><br>"
            f"<span{style2}>- Next/Prev Image {spacer * 0}:</span>"
            f"<span{style4}> Page[Up/Down]</span><br>"
            f"<span{style2}>- Next/Prev Label {spacer * 0}:</span>"
            f"<span{style4}> Arrow[Up/Down]</span><br>"
            )
        if self.categories:
            shortcuts += (
                f"<span{style2}>- Select Category {spacer * 0}:</span>"
                f"<span{style4}> 1-9</span><br>"
                )
        if self.mode == "classify":
            shortcuts += (
                f"<span{style2}>- Classify Object {spacer * 0}:</span>"
                f"<span{style4}> Mouse[Left]</span><br>"
                f"<span{style2}>- Unclassify      {spacer * 3}:</span>"
                f"<span{style4}> Mouse[Right]</span><br>"
                )
        else:
            shortcuts += (
                f"<span{style2}>- Decr/Incr Brush {spacer * 0}:</span>"
                f"<span{style4}> Arrow[Left/Right]</span><br>"
                f"<span{style2}>- Paint/Erase     {spacer * 4}:</span>"
                f"<span{style4}> Mouse[Left/Right]</span><br>"
                f"<span{style2}>- Fill Object     {spacer * 4}:</span>"
                f"<span{style4}> Ctrl+Mouse[Left]</span><br>"
                f"<span{style2}>- Delete Object   {spacer * 2}:</span>"
                f"<span{style4}> Ctrl+Mouse[Right]</span><br>"
                f"<span{style2}>- Pick Label      {spacer * 5}:</span>"
                f"<span{style4}> Shift+Mouse[Left]</span><br>"
                )
        self.info_short.setText(shortcuts)

#%% Function(s) test ----------------------------------------------------------

def export_test_data(X, y, path, n_images=10):

    """
    Export images (and masks) from load_data() to individual files
    (img_000.tif, img_000_mask.tif, ...) to test Annotate().
    """

    path.mkdir(parents=True, exist_ok=True)

    # Split stacks into individual images (no masks for class labels)
    if isinstance(X, list):
        imgs, msks = X, y
    else:
        imgs = list(X)
        msks = list(y) if (y is not None and y.ndim > 1) else None

    # Select evenly spaced images
    idxs = np.linspace(0, len(imgs) - 1, min(n_images, len(imgs))).astype(int)
    for i, idx in enumerate(idxs):
        io.imsave(
            path / f"img_{i:03d}.tif", imgs[idx].astype("float32"),
            check_contrast=False,
            )
        if msks is not None:
            msk = msks[idx]
            msk = msk.astype("uint16" if msk.max() > 255 else "uint8")
            io.imsave(
                path / f"img_{i:03d}_mask.tif", msk, check_contrast=False)

#%% Execute -------------------------------------------------------------------

if __name__ == "__main__":

    # Imports -----------------------------------------------------------------

    from bdtools.data.load import load_data

    # Initialize --------------------------------------------------------------

    # Dataset
    # dataset = "em_mito"
    # dataset = "fluo_tissue"
    dataset = "fluo_nuclei_instance"
    # dataset = "fluo_nuclei_semantic"
    # dataset = "sat_roads"

    # Annotate
    # mode = "semantic"
    # mode = "instance"
    mode = "classify"
    categories = ["round", "elongated", "dividing"] # None (no categories)
    n_images = 10

    # Paths
    local_path = Path(__file__).resolve().parents[1] / "_local"
    annotate_path = local_path / "_annotate" / dataset

    # Load --------------------------------------------------------------------

    # Export test data (first run only, masks are kept between sessions)
    if not annotate_path.exists():
        X, y = load_data(dataset, split="trn")
        export_test_data(X, y, annotate_path, n_images=n_images)

    # Annotate ----------------------------------------------------------------

    Annotate(annotate_path, mode=mode, categories=categories)
    napari.run()
