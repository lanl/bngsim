- **SSA and PSA runs of models with time-dependent rates or rate rules are
  faster, with the same trajectories.** Such a run steps over at least 1,000
  short intervals, however short the run is, and looked at every function in
  the model several times in each. It now evaluates only the functions that
  those rates, the rate rules and the event triggers read. The shortest run of
  BIOMD0000000235, a model of 734 functions, took 73 ms and takes 11 ms; the 31
  models we timed are 8 to 89% faster. A seed gives the same trajectory as
  before, to the last digit. Setting `BNGSIM_SSA_FULL_REFRESH=1` evaluates every
  function as before, to compare the two.
