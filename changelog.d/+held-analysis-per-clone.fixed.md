- **Sensitivity runs on clones of a model are set up quickly again where there is no C compiler.**
  With the engine that became the default in this release and the in-process compiler
  (MIR), the derivatives of the functions were worked out again for each clone of
  a model that had not been run itself: 1.9 s a clone for 200 functions. This is done
  once for a model and its clones, as before, and a clone now takes 0.1 s.
