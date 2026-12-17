# Compatibility shims for running the current ndlar_flow clone under the sim2x2 container, loaded
# automatically because this directory is on PYTHONPATH (CPython imports `sitecustomize` at
# interpreter startup). Three unrelated fixes live here; all are no-ops outside the bi207 flow step.
#
# (1) numpy >= 1.24 removed the long-deprecated scalar aliases (np.bool, np.int, np.float, ...).
#     The ndlar_flow clone still uses them (e.g. np.bool in a type annotation in
#     proto_nd_flow/reco/charge/raw_event_builder.py), which AttributeErrors under the container's
#     newer numpy. We restore them to the plain builtins they were deprecated in favor of. No-op on
#     any numpy that still defines the aliases.
#
# (2) ndlar_flow's get_anchor_unix_ts() hangs forever on pure-MC input (see the block below).
#
# (3) ndlar_flow's maybe_insert_unix_ts() raises on multi-chunk MC input when a chunk boundary
#     splits an io_group's data packets from their timestamp packet (see the block below).
import sys as _sys

import numpy as _np

for _name, _builtin in (("bool", bool), ("int", int), ("float", float), ("complex", complex),
                        ("object", object), ("str", str), ("long", int), ("unicode", str)):
    if not hasattr(_np, _name):
        try:
            setattr(_np, _name, _builtin)
        except Exception:
            pass


# --------------------------------------------------------------------------------------------------
# ndlar_flow RawEventGenerator.next() calls get_anchor_unix_ts() (raw_timestamp_utils.py) once, to
# recover an absolute unix-second anchor from the PACMAN timestamp (type-4) packets. Its core is:
#
#     anchor0 = u[0]
#     for anchor in itertools.count(anchor0):              # UNBOUNDED counter
#         anchor_unix_pkts = p[(u == anchor) & (packet_type == 4)]
#         if len(anchor_unix_pkts) > threshold:  break     # threshold defaults to 30
#
# Real PACMAN data (and dense beam/cosmic MC) has >30 type-4 packets stamped with each unix-second,
# so it breaks on the first candidate. A sparse larnd-sim MC file -- e.g. a Bi-207 calibration
# source: 5000 isolated, low-occupancy decays that larnd-sim's non-beam timing spreads ~100 ms apart
# over ~500 s -- has only ~13 type-4 packets per 1 s PACMAN rollover, never >30, so itertools.count
# climbs without bound and h5flow hangs at "Run loop on charge/raw_events 0/1" (a ~13k-packet file
# hung >2 h; on a login node the CPU watchdog SIGKILLs it -> "Killed"). Upstream has no is_mc guard
# and no config knob, so we swap in an O(N) equivalent returning the most-populated unix-ts label
# (the anchor the loop is hunting for). The absolute anchor is cosmetic for the charge analysis,
# which uses relative tick times.
#
# We patch at the module's REAL import (a meta_path post-import hook), not eagerly here: at
# sitecustomize time (deep in interpreter startup) proto_nd_flow is not yet safely importable, so an
# eager `import` fails silently and the patch never lands. The hook fires when h5flow itself imports
# the module, which always succeeds.
_TARGET = "proto_nd_flow.reco.charge.raw_timestamp_utils"


def _safe_get_anchor_unix_ts(packets, packet_msg_unix_ts, delay_extractor=None, threshold=30):
    u = _np.asarray(packet_msg_unix_ts)
    if u.size == 0:
        anchor = 0
    else:
        vals, counts = _np.unique(u, return_counts=True)
        anchor = int(vals[int(_np.argmax(counts))])
    if not getattr(_safe_get_anchor_unix_ts, "_announced", False):
        _sys.stderr.write("[npcompat] get_anchor_unix_ts: MC bypass active, anchor=%d\n" % anchor)
        _safe_get_anchor_unix_ts._announced = True
    return anchor


# --------------------------------------------------------------------------------------------------
# (3) ndlar_flow maybe_insert_unix_ts() (raw_timestamp_utils.py) guarantees packet_buffer[0] is a
#     timestamp (type-4) packet, so each chunk carries its own unix-second anchor. Upstream is:
#
#         def maybe_insert_unix_ts(packets):
#             if packets[0]['packet_type'] == 4:
#                 return packets
#             iog = packets[0]['io_group']
#             for p in packets:
#                 if p['io_group'] == iog and p['packet_type'] == 4:
#                     return np.insert(packets, [0], p)
#             raise RuntimeError(f'Could not find timestamp packet for io_group {iog}')
#
# larnd-sim (fee.py) stamps a type-4 TimestampPacket per io_group at each new event / new time-tick
# "message", so the packets DO exist -- but RawEventGenerator reads a file in chunks, and a chunk
# boundary can separate io_group `iog`'s data packets (start of chunk N) from the type-4 packet that
# governs them (end of chunk N-1). Upstream assumes every chunk is self-contained and raises. This
# is exactly what killed the multi-chunk FSD-Cube shower FLOW jobs ("Could not find timestamp packet
# for io_group 1" on the 2nd chunk); single-chunk files never hit it. For MC the absolute unix anchor
# is cosmetic (the charge analysis uses relative tick times; get_anchor_unix_ts is already bypassed
# above), so instead of failing we synthesize ONE leading type-4 packet for `iog`. Prepending exactly
# one packet matches the call site's unconditional `mc_assn = np.insert(mc_assn, [0], null)` for MC,
# keeping mc_assn aligned with packet_buffer. The two upstream fast-return paths are preserved byte
# for byte; only the RuntimeError path changes.
def _safe_maybe_insert_unix_ts(packets):
    if packets[0]['packet_type'] == 4:
        return packets
    iog = packets[0]['io_group']
    for p in packets:
        if p['io_group'] == iog and p['packet_type'] == 4:
            return _np.insert(packets, [0], p)
    # Upstream raises here. Synthesize a single leading type-4 packet for `iog` instead.
    ts_any = packets[packets['packet_type'] == 4]
    if len(ts_any):
        template = ts_any[:1].copy()            # reuse a real (other-io_group) type-4 record
    else:
        template = packets[:1].copy()           # no type-4 in this chunk at all: clone + retype
        template['packet_type'] = 4
    template['io_group'] = iog
    if not getattr(_safe_maybe_insert_unix_ts, "_announced", False):
        _sys.stderr.write("[npcompat] maybe_insert_unix_ts: MC chunk-boundary fallback active "
                          "(synthesizing leading type-4 for split io_group)\n")
        _safe_maybe_insert_unix_ts._announced = True
    return _np.insert(packets, [0], template[0])


def _apply_anchor_patch(mod):
    try:
        mod.get_anchor_unix_ts = _safe_get_anchor_unix_ts
        mod.maybe_insert_unix_ts = _safe_maybe_insert_unix_ts
        # raw_event_generator calls maybe_insert_unix_ts by bare name (a `from ... import`), so the
        # name it binds is whatever mod exposes at import time -- patching mod above (inside the
        # exec_module wrapper, before dependents' `from` import resolves) already covers that. We
        # also rebind on the generator module explicitly to cover the eager/already-imported path.
        gen = _sys.modules.get("proto_nd_flow.reco.charge.raw_event_generator")
        if gen is not None:
            if hasattr(gen, "get_anchor_unix_ts"):
                gen.get_anchor_unix_ts = _safe_get_anchor_unix_ts
            if hasattr(gen, "maybe_insert_unix_ts"):
                gen.maybe_insert_unix_ts = _safe_maybe_insert_unix_ts
        _sys.stderr.write("[npcompat] patched ndlar_flow get_anchor_unix_ts (MC anti-hang) "
                          "+ maybe_insert_unix_ts (MC chunk-boundary)\n")
    except Exception as _e:
        _sys.stderr.write("[npcompat] WARNING: could not patch raw_timestamp_utils: %r\n" % (_e,))


if _TARGET in _sys.modules:
    _apply_anchor_patch(_sys.modules[_TARGET])
else:
    import importlib.abc as _ila
    import importlib.util as _ilu

    class _AnchorPatchFinder(_ila.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != _TARGET:
                return None
            _sys.meta_path.remove(self)                    # avoid recursing into ourselves
            try:
                spec = _ilu.find_spec(name)
            finally:
                _sys.meta_path.insert(0, self)
            if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
                return None
            _orig_exec = spec.loader.exec_module

            def _exec_module(module, _orig_exec=_orig_exec):
                _orig_exec(module)
                _apply_anchor_patch(module)

            spec.loader.exec_module = _exec_module
            return spec

    _sys.meta_path.insert(0, _AnchorPatchFinder())
