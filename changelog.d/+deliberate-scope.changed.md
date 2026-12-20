- The documentation now says what BNGsim leaves out on purpose, and why, in a
  new section of "What BNGsim does". In place of an adjoint method, BNGsim
  splits the forward sensitivities across cores: on a published problem with
  4,088 parameters, 1,024 cores gave the gradient in 13 times less wall-clock
  time than AMICI's adjoint method on one core, at about 64 times the
  core-seconds. Delays, algebraic rules, fast reactions and the SBML qual
  package are used by 15 of the 1,083 curated BioModels with an SBML file.
  "When to use BNGsim" and the agent guide say the same.
