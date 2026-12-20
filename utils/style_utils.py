import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn.functional as F
import math

# region vgg tools
vgg16 = models.vgg16(pretrained=True).eval().to('cuda')
vgg16_normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
vgg16_layers = [11, 13, 15]

def get_vgg_feats(x):
    x = vgg16_normalize(x)
    final_ix = max(vgg16_layers)
    outputs = []

    for ix, layer in enumerate(vgg16.features):
        x = layer(x)
        if ix in vgg16_layers:
            outputs.append(x)
        if ix == final_ix:
            break
    return outputs
# endregion


# region l2 normalize
def l2_normalize(x, dim=1, eps=1e-6):
    return x / (x.norm(dim=dim, keepdim=True) + eps)
# endregion


# region topk uot guide loss
guide_map = None
def topk_uot_guide_loss(
    F_contents,             # [1, C, Hc, Wc]
    F_styles,               # [1, C, Hs, Ws]
    K=16,
    eps=0.05,               # 熵正则
    tau_row=None,           # 行软边际强度; None=硬约束
    tau_col=0.5,            # 列软边际强度; 抑制热门纹理
    num_iters=300,
    guide_w=1.0,
    guide_start_iter=1000,
    now_iter=None
):
    global guide_map
    
    F_content = torch.cat(F_contents, dim=1)
    F_style = torch.cat(F_styles, dim=1)
    
    assert F_content.dim() == 4 and F_style.dim() == 4
    assert F_content.size(0) == 1 and F_style.size(0) == 1

    device = F_content.device
    _, Cc, Hc, Wc = F_content.shape
    _, Cs, Hs, Ws = F_style.shape
    assert Cc == Cs, "Channel mismatch"

    X = F_content.view(1, Cc, Hc*Wc).transpose(1, 2).contiguous().squeeze(0)
    Y = F_style.view(1, Cs, Hs*Ws).transpose(1, 2).contiguous().squeeze(0)
    X = l2_normalize(X, dim=1)
    Y = l2_normalize(Y, dim=1)
    n, m = X.size(0), Y.size(0)

    if guide_map == None:
        sim = (X @ Y.t())
    else:
        sim = (X @ (Y + (guide_w * guide_map)).t())
    K = min(K, m)
    knn_sim_vals, knn_idx = torch.topk(sim, k=K, dim=1, largest=True, sorted=False)
    
    if guide_map == None:
        C_topk = (1.0 - knn_sim_vals).clamp_min(0.0)
    else:
        style_sim_topk = (X.unsqueeze(1) * Y[knn_idx]).sum(dim=-1)
        C_topk = (1.0 - style_sim_topk).clamp_min(0.0)

    K_sparse = torch.exp((-C_topk.detach() / eps))

    a = torch.full((n,), 1.0/n, device=device)

    deg = torch.bincount(knn_idx.reshape(-1), minlength=m).float().to(device)
    reachable = (deg > 0)
    b = torch.zeros(m, device=device)
    nJ = reachable.sum().clamp_min(1)
    b[reachable] = 1.0 / nJ
    b = b.clamp_min(1e-12)
    
    u = torch.ones(n, device=device)
    v = torch.ones(m, device=device)

    alpha_row = 1.0 if (tau_row is None) else float(tau_row) / (float(tau_row) + float(eps))
    alpha_col = 1.0 if (tau_col is None) else float(tau_col) / (float(tau_col) + float(eps))

    tiny = 1e-12

    with torch.no_grad():
        for _ in range(num_iters):
            Kv = (K_sparse * v[knn_idx]).sum(dim=1).clamp_min(tiny)
            u = (a / Kv) if alpha_row == 1.0 else (a / Kv) ** alpha_row
            Ku = (u.unsqueeze(1) * K_sparse)
            col_sum = torch.zeros_like(v)
            col_sum.scatter_add_(0, knn_idx.reshape(-1), Ku.reshape(-1))
            col_sum = col_sum.clamp_min(tiny)
            v = (b / col_sum) if alpha_col == 1.0 else (b / col_sum) ** alpha_col

    P_sparse = (u.unsqueeze(1) * K_sparse) * v[knn_idx]
    loss = (P_sparse * C_topk).sum()

    if now_iter < guide_start_iter: guide_map = None
    else:
        if now_iter == guide_start_iter : print("starting guide iter: ", guide_start_iter)
        with torch.no_grad():
            x2y = torch.zeros((m, X.size(1)), device=device)
            idx_flat = knn_idx.reshape(-1)
            val_flat = (P_sparse.unsqueeze(-1) * X.unsqueeze(1)).reshape(-1, X.size(1))
            x2y.scatter_add_(0, idx_flat[:, None].expand(-1, X.size(1)), val_flat)
            guide_map = l2_normalize(x2y, dim=1).detach()

    return loss
# endregion


# region mse content loss
def mse_content_loss(generated_features, content_features):
    content_loss = 0.0
    for g, c in zip(generated_features, content_features):
        content_loss += torch.nn.functional.mse_loss(g, c)
    return content_loss
# endregion


# region vgg content loss
def vgg_content_loss(render_features, content_features, stride_h, stride_w, eps: float = 1e-8):
    render_feature = torch.cat(render_features, dim=1)
    content_feature = torch.cat(content_features, dim=1)

    assert render_feature.shape == content_feature.shape
    assert render_feature.dim() == 4 and render_feature.size(0) == 1

    stride_h = math.floor(stride_h / 4)
    stride_w = math.floor(stride_w / 4)

    render_feat_unfolded = F.unfold(render_feature, kernel_size=(56, 56), stride=(stride_h, stride_w))
    patch_num = render_feat_unfolded.shape[-1]
    render_feat_patches = render_feat_unfolded.transpose(1, 2).reshape(patch_num, 768, 56, 56)

    content_feat_unfolded = F.unfold(content_feature, kernel_size=(56, 56), stride=(stride_h, stride_w))
    content_feat_patches = content_feat_unfolded.transpose(1, 2).reshape(patch_num, 768, 56, 56)

    loss = 0.0
    for i in range(patch_num):
        render_feat_patch = render_feat_patches[i]
        content_feat_patch = content_feat_patches[i]

        C, H, W = render_feat_patch.size()
        r = render_feat_patch.reshape(C, H * W)
        c = content_feat_patch.reshape(C, H * W)

        r = r / r.norm(p=2, dim=0, keepdim=True).clamp_min(eps)
        c = c / c.norm(p=2, dim=0, keepdim=True).clamp_min(eps)

        Sr = torch.mm(r.t(), r)
        Sc = torch.mm(c.t(), c)
        Dr = 1.0 - Sr
        Dc = 1.0 - Sc

        Dr = Dr / Dr.sum(dim=0, keepdim=True).clamp_min(eps)
        Dc = Dc / Dc.sum(dim=0, keepdim=True).clamp_min(eps)

        loss += (torch.abs(Dr-Dc).mean())*r.size(1)
    
    loss = (loss / patch_num)
    return loss
# endregion