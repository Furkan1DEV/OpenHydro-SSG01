"""Tasarim modulu: parametreli govde ureticisi, mesh ve STL disa aktarimi."""
from .mesh import (assembly_mesh, body_mesh, fin_box_mesh, signed_volume,
                   propeller_guard_mesh, propeller_duct_mesh)
from .optimize import optimize_design
from .presets import (PRESET_META, PRESET_NAMES, preset_meta, preset_meta_list,
                      preset_spec, preset_spec_trimmed, preset_thumbnail)
from .spec import DesignSpec
from .reference import SSG01_SCOPE, ssg01_spec
from .stl import stl_bytes, write_stl

__all__ = ["DesignSpec", "body_mesh", "fin_box_mesh", "assembly_mesh",
           "signed_volume", "propeller_guard_mesh", "propeller_duct_mesh", "stl_bytes",
           "write_stl", "preset_spec", "preset_spec_trimmed",
           "preset_meta", "preset_meta_list", "preset_thumbnail",
           "PRESET_NAMES", "PRESET_META", "optimize_design", "SSG01_SCOPE",
           "ssg01_spec"]
