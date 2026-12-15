import torch
import torch.nn as nn
import torch.nn.functional as F

class BaseAttentionModule(nn.Module):

    def __init__(self, in_channels, **kwargs):
        super(BaseAttentionModule, self).__init__()
        self.in_channels = in_channels
    
    def forward(self, x):
        raise NotImplementedError("Subclasses must implement the forward method")


class NonLocalModule(BaseAttentionModule):
    def __init__(self, in_channels, reduction=2, mode='embedded_gaussian', **kwargs):
      
        super(NonLocalModule, self).__init__(in_channels, **kwargs)
        self.in_channels = in_channels
        self.reduction = reduction
        self.mode = mode
        
        self.inter_channels = max(in_channels // reduction, 1)
        
        if mode in ['embedded_gaussian', 'dot_product']:
            self.theta = nn.Conv2d(in_channels, self.inter_channels, 
                                 kernel_size=1, stride=1, padding=0, bias=False)
            
            self.phi = nn.Conv2d(in_channels, self.inter_channels, 
                               kernel_size=1, stride=1, padding=0, bias=False)
            
        elif mode == 'concatenation':
            self.theta = nn.Conv2d(in_channels, self.inter_channels, 
                                 kernel_size=1, stride=1, padding=0, bias=False)
            self.phi = nn.Conv2d(in_channels, self.inter_channels, 
                               kernel_size=1, stride=1, padding=0, bias=False)
            self.concat_project = nn.Sequential(
                nn.Conv2d(self.inter_channels * 2, 1, kernel_size=1, stride=1, padding=0, bias=False),
                nn.ReLU()
            )
        
        self.g = nn.Conv2d(in_channels, self.inter_channels, 
                         kernel_size=1, stride=1, padding=0, bias=False)

        self.W = nn.Sequential(
            nn.Conv2d(self.inter_channels, in_channels, 
                     kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(in_channels)
        )

        nn.init.constant_(self.W[1].weight, 0)
        nn.init.constant_(self.W[1].bias, 0)
    
    def forward(self, x):
        
        batch_size, channels, height, width = x.size()
        
        g_x = self.g(x)  # (B, C, H, W) -> (B, C//r, H, W)
        g_x = g_x.view(batch_size, self.inter_channels, -1)  # (B, C//r, H*W)
        g_x = g_x.permute(0, 2, 1)  # (B, H*W, C//r)
        
        if self.mode == 'gaussian':
            theta_x = x.view(batch_size, self.in_channels, -1)  # (B, C, H*W)
            theta_x = theta_x.permute(0, 2, 1)  # (B, H*W, C)
            phi_x = x.view(batch_size, self.in_channels, -1)  # (B, C, H*W)
            
            f = torch.matmul(theta_x, phi_x)  # (B, H*W, H*W)
            f_div_C = F.softmax(f, dim=-1)
            
        elif self.mode == 'embedded_gaussian':
            theta_x = self.theta(x)  # (B, C, H, W) -> (B, C//r, H, W)
            theta_x = theta_x.view(batch_size, self.inter_channels, -1)  # (B, C//r, H*W)
            theta_x = theta_x.permute(0, 2, 1)  # (B, H*W, C//r)
            
            phi_x = self.phi(x)  # (B, C, H, W) -> (B, C//r, H, W)
            phi_x = phi_x.view(batch_size, self.inter_channels, -1)  # (B, C//r, H*W)
            
            f = torch.matmul(theta_x, phi_x)  # (B, H*W, H*W)
            f_div_C = F.softmax(f, dim=-1)
            
        elif self.mode == 'dot_product':
            theta_x = self.theta(x)  # (B, C, H, W) -> (B, C//r, H, W)
            theta_x = theta_x.view(batch_size, self.inter_channels, -1)  # (B, C//r, H*W)
            theta_x = theta_x.permute(0, 2, 1)  # (B, H*W, C//r)
            
            phi_x = self.phi(x)  # (B, C, H, W) -> (B, C//r, H, W)
            phi_x = phi_x.view(batch_size, self.inter_channels, -1)  # (B, C//r, H*W)
            
            f = torch.matmul(theta_x, phi_x)  # (B, H*W, H*W)
            f_div_C = f / float(height * width)  
            
        elif self.mode == 'concatenation':
            # theta: query, phi: key
            theta_x = self.theta(x).view(batch_size, self.inter_channels, -1)  # (B, C//r, H*W)
            phi_x = self.phi(x).view(batch_size, self.inter_channels, -1)      # (B, C//r, H*W)
            
            # theta_x: (B, C//r, H*W) -> (B, C//r, H*W, 1)
            # phi_x:   (B, C//r, H*W) -> (B, C//r, 1, H*W)
            theta_x = theta_x.unsqueeze(-1)
            phi_x = phi_x.unsqueeze(-2)
            
            concat_feature = torch.cat([theta_x.expand(-1, -1, -1, phi_x.size(-1)),
                                        phi_x.expand(-1, -1, theta_x.size(2), -1)], dim=1)
            
            f = self.concat_project(concat_feature)  # (B, 1, H*W, H*W)
            f = f.view(batch_size, height * width, height * width)

            f_div_C = F.softmax(f, dim=-1)
        
        y = torch.matmul(f_div_C, g_x)  # (B, H*W, H*W) × (B, H*W, C//r) -> (B, H*W, C//r)
        y = y.permute(0, 2, 1)  # (B, C//r, H*W)
        y = y.view(batch_size, self.inter_channels, height, width)  # (B, C//r, H, W)
        
        W_y = self.W(y)  # (B, C//r, H, W) -> (B, C, H, W)
        
        z = W_y + x  # (B, C, H, W)
        
        return z
    

class DualModalNonLocal(nn.Module):
    """Cross-Modal Semantic Alignment (CMSA) module.

    This module corresponds to the CMSA component described in the paper.
    It combines intra-modal self-attention with inter-modal cross-attention
    to achieve semantic alignment between OCT and CFP features.
    """

    def __init__(self, in_channels, reduction=2, cross_modal_ratio=0.3):
        super().__init__()
        self.in_channels = in_channels
        self.inter_channels = in_channels // reduction
        self.cross_modal_ratio = cross_modal_ratio
        
        self.oct_encoder = nn.Sequential(
            nn.Conv2d(in_channels, self.inter_channels, 1),
            nn.BatchNorm2d(self.inter_channels),
            nn.ReLU(inplace=True)
        )
        
        self.cfp_encoder = nn.Sequential(
            nn.Conv2d(in_channels, self.inter_channels, 1),
            nn.BatchNorm2d(self.inter_channels), 
            nn.ReLU(inplace=True)
        )
        
        self.oct_self_attention = NonLocalModule(in_channels, reduction)
        self.cfp_self_attention = NonLocalModule(in_channels, reduction)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.inter_channels,
            num_heads=max(1, self.inter_channels // 64),
            batch_first=True,
            dropout=0.1
        )
        
        self.oct_fusion = nn.Sequential(
            nn.Conv2d(self.inter_channels + in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels)
        )
        
        self.cfp_fusion = nn.Sequential(
            nn.Conv2d(self.inter_channels + in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels)
        )
        
        self.cross_modal_weight = nn.Parameter(torch.tensor(cross_modal_ratio))
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, oct_features, cfp_features, return_attn=False):

        B, C, H, W = oct_features.shape
        
        oct_self_enhanced = self.oct_self_attention(oct_features)
        cfp_self_enhanced = self.cfp_self_attention(cfp_features)
        
        oct_encoded = self.oct_encoder(oct_features)  # (B, C//r, H, W)
        cfp_encoded = self.cfp_encoder(cfp_features)  # (B, C//r, H, W)

        oct_seq = oct_encoded.view(B, self.inter_channels, -1).permute(0, 2, 1)  # (B, HW, C//r)
        cfp_seq = cfp_encoded.view(B, self.inter_channels, -1).permute(0, 2, 1)  # (B, HW, C//r)
        
        oct_cross, oct_attn_weights = self.cross_attention(oct_seq, cfp_seq, cfp_seq)

        cfp_cross, cfp_attn_weights = self.cross_attention(cfp_seq, oct_seq, oct_seq)

        oct_cross = oct_cross.permute(0, 2, 1).view(B, self.inter_channels, H, W)
        cfp_cross = cfp_cross.permute(0, 2, 1).view(B, self.inter_channels, H, W)
        
        oct_combined = torch.cat([oct_cross, oct_self_enhanced], dim=1)
        cfp_combined = torch.cat([cfp_cross, cfp_self_enhanced], dim=1)
        
        enhanced_oct = self.oct_fusion(oct_combined)
        enhanced_cfp = self.cfp_fusion(cfp_combined)
        
        weight = torch.sigmoid(self.cross_modal_weight)
        enhanced_oct = oct_features + weight * enhanced_oct
        enhanced_cfp = cfp_features + weight * enhanced_cfp
        
        if return_attn:
            return enhanced_oct, enhanced_cfp, oct_attn_weights, cfp_attn_weights
        
        return enhanced_oct, enhanced_cfp


def get_attention_module(attention_type, in_channels, **kwargs):
    
    attention_modules = {
        'non_local': NonLocalModule,
        'dual_modal_non_local': DualModalNonLocal,
        'none': None 
    }
    
    if attention_type not in attention_modules:
        supported_types = list(attention_modules.keys())
        raise ValueError(f"Not supported: {attention_type}, supported: {supported_types}")
    
    if attention_type == 'none':
        return None
    
    return attention_modules[attention_type](in_channels, **kwargs)



