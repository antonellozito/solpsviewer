"""The 3D view of the 2D tab (PyVista): data, scene, widget."""

GROUPS = ("Vessel", "Structure", "Flux surfaces", "Field lines",
          "Plasma quantity", "Wall quantity", "Tracers", "Chords",
          "Lines of sight")
#                                                         opacity groups
SHELL_RHO = (0.2, 0.4, 0.6, 0.8, 1.0, 1.015, 1.03, 1.045, 1.06, 1.075,
             1.09, 1.105)               # rho_p of the shells of a quantity
#                                         in its transparency mode
