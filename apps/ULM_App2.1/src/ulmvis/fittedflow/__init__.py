"""Fitted-flow microbubble animation (section-speed R1), merged from the standalone
FittedFlow_SectionSpeed_R1 package of 8 Nov 2026.

Numerical code only: no Qt/VTK imports. Rendering lives in
``ulmvis.rendering.fittedflow_look`` and the command line in ``ulmvis.app.fittedflow``.

Bubbles are synthetic tracers driven by per-segment fitted peak speeds; each segment
injects/removes particles independently (no junction flow conservation).
"""
