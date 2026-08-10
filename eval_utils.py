import numpy as np
from skimage.metrics import structural_similarity as _ssim_fn


def compute_gradient_rmse(pred_img, gt_img):
    """ RMSE of gradients averaged over whole field.
    Lower is better
     """
    gx_pr, gy_pr = np.gradient(pred_img)
    gx_gt, gy_gt = np.gradient(gt_img)
    pred_mag = np.sqrt(gx_pr ** 2 + gy_pr ** 2)
    gt_mag   = np.sqrt(gx_gt ** 2 + gy_gt ** 2)
    return float(np.sqrt(np.mean((pred_mag - gt_mag) ** 2)))


def compute_ssim(pred_img, gt_img, data_range, win_size=None):
    """ Structural similarity measure between predicted field and ground truth
    Higher is better, maximum is 1.
    """
    kwargs = dict(data_range=data_range)
    if win_size is not None:
        kwargs['win_size'] = win_size
    return float(_ssim_fn(gt_img, pred_img, **kwargs))


def compute_nlpd(pred_img, pred_std_img, gt_img):
    """Mean negative log predictive density averaged over whole field
    Lower is better.
    """
    var  = np.square(pred_std_img)
    err2 = np.square(pred_img - gt_img)
    return float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * err2 / var))


def compute_standardized_mse(pred_img, pred_std_img, gt_img):
    """Mean of (squared error / predictive variance) averaged over whole field

    Values near 1 indicate well-calibrated uncertainty,
    >1 means overconfident, <1 is underconfident.
    """
    var  = np.square(pred_std_img)
    err2 = np.square(pred_img - gt_img)
    return float(np.mean(err2 / var))


def print_results_table(rows, title="Final metrics"):
    """Print a formatted results table.

    Parameters
    ----------
    rows : list of dict, each with keys: label, rmse, smse, grmse, ssim3,
           and optionally nlpd, vmse (uncertainty-calibration metrics,
           omitted from the table if absent from every row)
    title : str
    """
    has_calib = all(('nlpd' in r and 'vmse' in r) for r in rows)
    cw = 8
    nw = max(14, max(len(r['label']) for r in rows) + 2)
    hdr = f"  {'Model':<{nw}} {'RMSE':>{cw}} {'SMSE':>{cw}} {'GRMSE':>{cw}} {'SSIM3':>{cw}}"
    if has_calib:
        hdr += f" {'NLPD':>{cw}} {'VMSE':>{cw}}"
    sep = "  " + "─" * (len(hdr) - 2)
    bar = "═" * len(hdr)
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)
    print(hdr)
    print(sep)
    for r in rows:
        line = (f"  {r['label']:<{nw}} "
                f"{r['rmse']:>{cw}.4f} "
                f"{r['smse']:>{cw}.4f} "
                f"{r['grmse']:>{cw}.4f} "
                f"{r['ssim3']:>{cw}.4f}")
        if has_calib:
            line += f" {r['nlpd']:>{cw}.4f} {r['vmse']:>{cw}.4f}"
        print(line)
    print()
