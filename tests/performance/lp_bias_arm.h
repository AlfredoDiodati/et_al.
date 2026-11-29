#pragma once

/* The contract between tests/performance/lp_bias_candidates.c and the two
   copies of tests/performance/lp_bias_arm.c it links against, one compiled
   against a baseline source tree and one against a candidate tree. The
   headers are static inline behind #pragma once, so the two trees cannot
   share a translation unit; only plain scalars and arrays cross here. */

/* The shape of every series: a local projection as the scoredriven_validation
   calibration fits it. */
enum { LP_BIAS_ARM_K = 5, LP_BIAS_ARM_LAGS = 4, LP_BIAS_ARM_HOR = 15, LP_BIAS_ARM_T = 400 };

/* Values one call writes: both states' b_d (the linear model fills the first
   half), K x (hor + 1) x K each, then l, B, redrawn, rule_met and status. */
enum { LP_BIAS_ARM_VALUES = 2 * LP_BIAS_ARM_K * (LP_BIAS_ARM_HOR + 1) * LP_BIAS_ARM_K + 5 };

/* The bootstrap bias of series `series` (simulated from rng_new(20261230,
   series)), for the linear model (state_dependent 0) or the state-dependent
   one with the causal HP weight (1), on each horizon's own rows (common 0) or
   on common rows (1), with exactly `draws` draws, the stream
   rng_new(20261231, series). out receives LP_BIAS_ARM_VALUES doubles. */
void LP_BIAS_ARM_ENTRY(int series, int state_dependent, int common, int draws, double *out);
