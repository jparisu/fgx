I want you to write a Python script to execute a validation process for a set of arguments given, with the following requirements:

1. The arguments to the process must be written down in the own script by hand. If the user wants to change them, they must edit the script and re-run it.
For each argument valid in validation process, it requires a list with different values for the suite:

2. The reports must be stored in a directory called "validation_reports" by default (but user can change it by argument). Each time a report is finished, it is stored in such directory.
Every time the script is executed, it must check if a specific configuration report already exists. If so, skip it and continue with the rest. For this, the report file must have every information regarding the configuration, including the random seed.

3. The report directory must be passed as argument. If exists, check the reports inside to not repeat the same configuration. If not exists, create it. Another argument may force to repeat every report.

The arguments are these. Remember that they all could be lists. Sometimes the configuration suite can handle them, and some others it must be an outside loop:

- RandomSeed: random seed for the data generation
- N: number of samples
- Corr: correlation between x1 and x2
- Distribution: distribution of the x1 data
- Distribution: distribution of the x2 data
- Marginal bandwidth: bandwidth parameter for the marginal estimation, it may be given as silverman factor, standard deviation factor, or directly as a value. If empty, no marginal estimation is performed.
- Kernel type: type of kernel to use in the estimation (e.g., Gaussian, Epanechnikov, etc.)
- Kernel Bandwidth: bandwidth parameter for the kernel estimation, it may be given as silverman factor, standard deviation factor, or directly as a value.
- Locality: localities different than marginal or kernel (uniform and delta)
- Features: subset of features to validate
