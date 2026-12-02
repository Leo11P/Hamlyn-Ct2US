"""Phase 2 — temporal synchronisation.

Each stream has a nominal absolute clock (CSV unix_time of its PC, or the
iPhone creation date + PTS). Motion-energy signals (frame differences; on the
US: inside the sector, unique frames only) and optionally probe-marker speed
are cross-correlated to estimate a constant offset per stream:

    t_reference = t_stream_nominal + offset_s
"""
