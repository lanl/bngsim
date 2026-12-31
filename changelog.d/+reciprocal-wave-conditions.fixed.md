- **A clock condition on `sec`, `csc` or `cot` switches at each pole.** On the default
  engine `if(sec(w*time())>0, c, 2*c)` never switched and gave a wrong trajectory, and
  one on `cot` missed every second switch. `tan` and `1/cos` were right.
