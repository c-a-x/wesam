# Third-party code

## SAM2

`third_party/sam2/` contains the SAM2 code vendored from Meta's SAM2 repository:

- Upstream: <https://github.com/facebookresearch/sam2>
- The original copyright headers are preserved in the source files.
- SAM2 is distributed under its upstream license. Consult the upstream repository for the applicable license and model terms before redistribution.

The package keeps its upstream import name, `sam2`. `duetsam/__init__.py` adds `third_party/` to `sys.path` so existing SAM2 imports and Hydra configuration names continue to work. A root-level `sam2` symlink is retained for backward compatibility.

## Compatibility stub

`third_party/compat/icecream.py` is a local compatibility stub used only by the optional SAM1 backend. It is not used by the default SAM2 workflow.
