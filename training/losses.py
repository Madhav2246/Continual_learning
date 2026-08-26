import torch
import torch.nn.functional as F


def total_loss_fn(
    outputs,
    targets,
    features,
    old_features,
    old_outputs,
    ewc_loss,
    config,
):
    use_feature_distill = config.get("use_feature_distill", True)
    use_logit_distill = config.get("use_logit_distill", True)
    use_ewc = config.get("use_ewc", True)

    ce = F.cross_entropy(outputs, targets)

    feat_loss = torch.tensor(0.0, device=outputs.device)
    if use_feature_distill and old_features is not None:
        old_features = old_features.detach()
        features_norm = F.normalize(features, dim=1)
        old_features_norm = F.normalize(old_features, dim=1)
        feat_loss = F.mse_loss(features_norm, old_features_norm)

    kd_loss = torch.tensor(0.0, device=outputs.device)
    if use_logit_distill and old_outputs is not None:
        old_outputs = old_outputs.detach()
        kd_loss = F.kl_div(
            F.log_softmax(outputs / 2.0, dim=1),
            F.softmax(old_outputs / 2.0, dim=1),
            reduction="batchmean",
        ) * (2.0 * 2.0)

    if use_ewc:
        ewc_term = ewc_loss if isinstance(ewc_loss, torch.Tensor) else torch.tensor(ewc_loss, device=outputs.device, dtype=outputs.dtype)
    else:
        ewc_term = torch.tensor(0.0, device=outputs.device, dtype=outputs.dtype)

    total = (
        ce
        + config.get("lambda_feat", 0.0) * feat_loss
        + config.get("lambda_ewc", 0.0) * ewc_term
        + config.get("lambda_kd", 0.5) * kd_loss
    )

    return total, ce.item(), feat_loss.item(), kd_loss.item(), ewc_term.item()