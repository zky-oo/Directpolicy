"""Format validated results as the stdout-only Markdown report."""
from summarize_micro import DESCRIPTIVES, DISPLAY_ARMS, METRICS


def stats_text(row):
    lower, upper = row['seed_block_bootstrap_95_ci']
    return '{:+.5f} [{:+.5f}, {:+.5f}], p={:.4g}'.format(
        row['mean_difference'], lower, upper, row['wilcoxon_p_exact_two_sided'])


def show(label):
    return label.split('waist_v2_', 1)[-1]


def render(data):
    print('# waist_v2 PredActor coherent classifier guidance')
    print()
    print('InterHuman IsaacGym flat evaluation, 16 production batches × six profiles. Each CG scale has 18 Dev and 30 Unseen episodes. The checkpoint and waist D455 pose match exp23a. Simulation used deterministic FP32, 20 ms actuation delay, and 10.0 s episodes.')
    print()
    smoke = data['smoke']['smoke']
    print('The separate seed-501 smoke batch at scale 0.5 matched all {} flat episode metric schemas. All {:,} replans returned finite actions and states and produced nonzero FP32 gradients with respect to the rigid-motion correction of predicted state. The maximum absolute gradient component per update ranged from {:.4g} to {:.4g}.'.format(
        smoke['matching_schemas'], smoke['gradient_calls'], smoke['min_gradient_max_abs'], smoke['max_gradient_max_abs']))
    repeat = data['smoke']['production_repeat']
    print('The uninstrumented repeat matched survival on {}/6 profiles. The largest absolute mean-cost difference was {:.4g}.'.format(
        repeat['survival_matches'], repeat['max_abs_metric_delta']['mean_cost']))
    print()
    print('## Flat locomotion')
    print()
    print('| Cohort | Sampler | Survived | Mean cost | Tracking cost | Stop cost | dz (m) | Plan mean (ms) | Plan p95 (ms) |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for split, arms in data['summary'].items():
        for arm in DISPLAY_ARMS:
            x = arms[arm]
            print('| {} | {} | {}/{} | {:.5f} | {:.5f} | {:.5f} | {:+.4f} | {:.2f} | {:.2f} |'.format(
                split, arm, x['survivors'], x['episodes'], *(x[metric] for metric in DESCRIPTIVES)))
    print()
    print('Plan mean and p95 columns average the per-episode estimates. Archived exp23a and the new batches ran under separate simulator loads. The idle-GPU benchmark provides the controlled timing comparison. The JSON includes cfg_step2_s1.1, every episode, and all six profile breakdowns.')
    print()
    print('## Paired effects')
    print()
    print('Differences are CG minus reference, paired by seed and profile. Costs show 10,000-replicate seed-block bootstrap 95% CIs and exact two-sided Wilcoxon p-values. Survival shows paired Newcombe Method 10 95% CIs and exact two-sided McNemar p-values. The episode-level exact tests are unadjusted and do not account for profiles sharing a seed. The combined bootstrap resamples Dev and Unseen seeds separately.')
    print()
    print('| Cohort | CG vs reference | Survival Δ pp [95% CI], p | Mean cost Δ [95% CI], p | Tracking Δ [95% CI], p | Stop Δ [95% CI], p |')
    print('|---|---|---:|---:|---:|---:|')
    for split, rows in data['paired_contrasts'].items():
        for row in rows:
            survival = row['survived']
            low, high = survival['newcombe_method10_95_ci']
            surv_text = '{:+.1f} [{:+.1f}, {:+.1f}], p={:.4g}'.format(
                100 * survival['risk_difference'], 100 * low, 100 * high, survival['mcnemar_p_exact_two_sided'])
            print('| {} | {} vs {} | {} | {} | {} | {} |'.format(
                split, row['treatment'], row['reference'], surv_text, *(stats_text(row[m]) for m in METRICS)))
    print()
    print('## RTX 3090 GPU 0 inference')
    print()
    print('Batch size 1 and synchronized wall time in milliseconds. Each measured row uses 250 calls after 25 warmup calls. The fixture uses archived simulated waist D455 history, runtime proprioception shape, and a normalized flat walk-turn command.')
    print()
    print('| Precision | Sampler | Mean | p50 | p95 |')
    print('|---|---|---:|---:|---:|')
    benchmark = data['latency_benchmark']
    for precision, samplers in benchmark['latency'].items():
        for name, result in samplers.items():
            if not result['valid']:
                print('| {} | {} | {} | | |'.format(precision, show(name), result['error'].replace('|', '/')))
                continue
            print('| {} | {} | {:.3f} | {:.3f} | {:.3f} |'.format(
                precision, show(name), result['mean'], result['p50'], result['p95']))
    print()
    print('| Precision | CG scale 0.5 ÷ step-2 CFG | CG scale 1.0 ÷ step-2 CFG |')
    print('|---|---:|---:|')
    for precision, scales in benchmark['latency_ratios'].items():
        ratios = [('{:.6f}×'.format(scales[s]['cg_over_cfg']['mean']) if s in scales else '—') for s in ('0.5', '1.0')]
        print('| {} | {} | {} |'.format(precision, *ratios))
    print()
    repeat = benchmark.get('bf16_cfg_repeat')
    if repeat:
        print('BF16 step-2 CFG showed two timing regimes. The primary run had {}/250 calls below 60 ms. The independent repeat had {}/250 below 60 ms and mean / p50 / p95 of {:.3f} / {:.3f} / {:.3f} ms. The ratios above use the primary run.'.format(repeat['primary_samples_below_60_ms'], repeat['samples_below_60_ms'], repeat['mean'], repeat['p50'], repeat['p95']))
        print()
    print('FP16 and BF16 took autocast through the denoiser, with the coherent derivative evaluated in FP32. All precision arms used the same math SDPA backend.')
    print()
    print('Off runs a single conditional branch at each of the two DDIM stages. Static step-2 CFG batches the conditional and null-command branches in the second stage and has an archived ONNX export verified with ONNX Runtime. Coherent CG uses a local FP32 autograd derivative through predicted-state rigid motion and a data-dependent backtracking loop. Both outer no_grad() and inference_mode() worked because the reference explicitly re-enabled gradients and disabled inference mode around that calculation. Disabling the local gradient scope failed. The current CG implementation requires a rewrite or custom implementation for a static TensorRT engine.')
    print()

