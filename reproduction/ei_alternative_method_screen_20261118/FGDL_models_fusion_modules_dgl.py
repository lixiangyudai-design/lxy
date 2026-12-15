import torch
import torch.nn as nn


class ConcatFusion_DGL(nn.Module):
    def __init__(self, input_dim=512*2, output_dim=100):
        super(ConcatFusion_DGL, self).__init__()
        self.fc_out = nn.Linear(input_dim, output_dim)
        
    def forward(self, x, y):
        
        concat_feature = torch.cat((x, y), dim=1)  # [B, D1+D2]
        
        concat_feature_detached = concat_feature.detach()
        
        output = self.fc_out(concat_feature_detached)
        
        x_out = self.fc_out(torch.cat((x, torch.zeros_like(y)), dim=1))
        
        y_out = self.fc_out(torch.cat((torch.zeros_like(x), y), dim=1))
        
        return x_out, y_out, output


class SumFusion_DGL(nn.Module):
   
    def __init__(self, input_dim=512, output_dim=100):
        
        super(SumFusion_DGL, self).__init__()
        self.fc_x = nn.Linear(input_dim, output_dim)
        self.fc_y = nn.Linear(input_dim, output_dim)

    def forward(self, x, y):
        
        outx = self.fc_x(x)
        outy = self.fc_y(y)
        
        x_detached = x.detach()
        y_detached = y.detach()
        
        output = self.fc_x(x_detached) + self.fc_y(y_detached)
        
        return outx, outy, output


class GatedFusion_DGL(nn.Module):
    def __init__(self, input_dim=512, dim=512, output_dim=100, x_gate=True):
        
        super(GatedFusion_DGL, self).__init__()
        
        self.fc_x = nn.Linear(input_dim, dim)
        self.fc_y = nn.Linear(input_dim, dim)
        self.fc_out = nn.Linear(dim, output_dim)
        self.x_gate = x_gate
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, y):
        
        out_x = self.fc_x(x)
        out_y = self.fc_y(y)
        
        x_detached = out_x.detach()
        y_detached = out_y.detach()
        
        if self.x_gate:
            gate = self.sigmoid(x_detached)
            output = self.fc_out(torch.mul(gate, y_detached))
        else:
            gate = self.sigmoid(y_detached)
            output = self.fc_out(torch.mul(x_detached, gate))
        
        gate_x = self.sigmoid(out_x)
        out_x = self.fc_out(torch.mul(gate_x, out_x))
        
        gate_y = self.sigmoid(out_y)
        out_y = self.fc_out(torch.mul(gate_y, out_y))
        
        return out_x, out_y, output


class CrossAttentionFusion_DGL(nn.Module):
    
    def __init__(self, input_dim=512, output_dim=100, num_heads=8):
        
        super(CrossAttentionFusion_DGL, self).__init__()
        
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=input_dim, 
            num_heads=num_heads,
            batch_first=True
        )
        
        self.fc_out = nn.Linear(input_dim * 2, output_dim)
        self.fc_x = nn.Linear(input_dim, output_dim)
        self.fc_y = nn.Linear(input_dim, output_dim)
        
    def forward(self, x, y):
        
        x_seq = x.unsqueeze(1)  # [B, 1, D]
        y_seq = y.unsqueeze(1)  # [B, 1, D]
        
        x_attended, _ = self.cross_attention(x_seq, y_seq, y_seq)
        x_attended = x_attended.squeeze(1)  # [B, D]
        
        y_attended, _ = self.cross_attention(y_seq, x_seq, x_seq)
        y_attended = y_attended.squeeze(1)  # [B, D]
        
        fused_feature = torch.cat([x_attended, y_attended], dim=1)  # [B, 2D]
        
        fused_feature_detached = fused_feature.detach()
        
        output = self.fc_out(fused_feature_detached)
        
        x_out = self.fc_x(x)
        y_out = self.fc_y(y)
        
        return x_out, y_out, output


def get_fusion_module(fusion_type, input_dim, output_dim, use_dgl=True):
    
    if not use_dgl:
        raise NotImplementedError("Please use the fusion module of the DGL version.")
    
    if fusion_type == 'concat':
        return ConcatFusion_DGL(input_dim=input_dim*2, output_dim=output_dim)
    elif fusion_type == 'sum':
        return SumFusion_DGL(input_dim=input_dim, output_dim=output_dim)
    elif fusion_type == 'gated':
        return GatedFusion_DGL(input_dim=input_dim, output_dim=output_dim)
    elif fusion_type == 'cross_attention':
        return CrossAttentionFusion_DGL(input_dim=input_dim, output_dim=output_dim)
    else:
        raise ValueError(f"Unsupported fusion type: {fusion_type}")


# ==================== Usage Example ====================
if __name__ == "__main__":
    # Test code
    batch_size = 4
    feature_dim = 512
    num_classes = 6
    
    oct_features = torch.randn(batch_size, feature_dim)
    cfp_features = torch.randn(batch_size, feature_dim)
    
    print("=" * 60)
    print("DGL Fusion Module Test")
    print("=" * 60)
    
    # Test various fusion types
    fusion_types = ['concat', 'sum', 'gated', 'cross_attention']
    
    for fusion_type in fusion_types:
        print(f"\nTesting {fusion_type.upper()} Fusion:")
        print("-" * 60)
        
        # Create fusion module
        fusion_module = get_fusion_module(
            fusion_type=fusion_type,
            input_dim=feature_dim,
            output_dim=num_classes,
            use_dgl=True
        )
        
        # Forward pass
        oct_out, cfp_out, fusion_out = fusion_module(oct_features, cfp_features)
        
        print(f"  OCT single-modal output shape: {oct_out.shape}")
        print(f"  CFP single-modal output shape: {cfp_out.shape}")
        print(f"  Fusion output shape: {fusion_out.shape}")
        
        # Check gradient flow
        fusion_out.sum().backward()
        print(f"  ✅ Gradient backpropagation successful")
        
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)
