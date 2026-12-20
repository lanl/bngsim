- The documentation now says what BNGsim leaves out on purpose, and why, in a
  new section of "What BNGsim does". In place of an adjoint method, BNGsim
  splits the forward sensitivities across cores: on the model of a published
  fitting problem, a gradient over 4,088 of its parameters at 10 of its
  conditions came to 13 times less wall-clock time on 1,024 cores than AMICI's
  adjoint method on one core, at about 64 times the core-seconds, so it is
  faster only with more than about 64 cores for each condition. Delays,
  algebraic rules, fast reactions and the SBML qual package are used by 15 of
  the 1,083 curated BioModels with an SBML file. "When to use BNGsim" and the
  agent guide say the same.
