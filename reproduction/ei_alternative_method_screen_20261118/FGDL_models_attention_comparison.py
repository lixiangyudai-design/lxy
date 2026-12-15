import torch
import torch.nn as nn
import torch.nn.functional as F
import math
try:
    from .resnet import ResNet, BasicBlock, Bottleneck
    from .attention_modules import *
except ImportError:
    from resnet import ResNet, BasicBlock, Bottleneck
    from attention_modules import *

try:
    from .fusion_modules_dgl import (
        ConcatFusion_DGL,
        SumFusion_DGL,
        GatedFusion_DGL,
        CrossAttentionFusion_DGL,
        get_fusion_module as get_dgl_fusion_module,
    )
    DGL_AVAILABLE = True
except Exception:
    try:
        from DGL.models_non.fusion_modules_dgl import (
            ConcatFusion_DGL,
            SumFusion_DGL,
            GatedFusion_DGL,
            CrossAttentionFusion_DGL,
            get_fusion_module as get_dgl_fusion_module,
        )
        DGL_AVAILABLE = True
    except Exception:
        import sys, os, importlib
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if current_dir not in sys.path:
            sys.path.insert(0, current_dir)
        try:
            mod = importlib.import_module("fusion_modules_dgl")
            ConcatFusion_DGL = getattr(mod, "ConcatFusion_DGL")
            SumFusion_DGL = getattr(mod, "SumFusion_DGL")
            GatedFusion_DGL = getattr(mod, "GatedFusion_DGL")
            CrossAttentionFusion_DGL = getattr(mod, "CrossAttentionFusion_DGL")
            get_dgl_fusion_module = getattr(mod, "get_fusion_module")
            DGL_AVAILABLE = True
        except Exception as e:
            DGL_AVAILABLE = False


class ConcatFusion(nn.Module):
    def __init__(self, feature_dim):
        super(ConcatFusion, self).__init__()
        
        
    def forward(self, oct_features, cfp_features):
        return oct_features, cfp_features


class DualBranchFusionResNet(nn.Module):
    def __init__(self, block, layers, num_classes=4, fusion_type='concat', 
                 heatmap=False, feature_extracting=False, pretrained=True, 
                 multi_task=False, attention_type='none', attention_kwargs=None, use_dgl=False):
        super(DualBranchFusionResNet, self).__init__()
        self.num_classes = num_classes
        self.heatmap = heatmap
        self.feature_extracting = feature_extracting
        self.fusion_type = fusion_type
        self.multi_task = multi_task 
        self.attention_type = attention_type
        self.use_dgl = use_dgl  
        
        if attention_kwargs is None:
            attention_kwargs = {}
        self.attention_kwargs = attention_kwargs
    
        
        if block == BasicBlock:
            single_feature_dim = 512
        else:  # Bottleneck
            single_feature_dim = 512 * 4
        
        fused_feature_dim = single_feature_dim * 2
        
        self.oct_branch = self._create_resnet_branch(block, layers, pretrained)
        self.cfp_branch = self._create_resnet_branch(block, layers, pretrained)

        if attention_type == 'none':
            self.oct_branch.attention = None
            self.cfp_branch.attention = None
        elif attention_type in ['dual_modal_non_local', 'cross_modal_non_local']:
            self.oct_branch.attention = None
            self.cfp_branch.attention = None
            self.dual_modal_attention = get_attention_module(attention_type, single_feature_dim, **attention_kwargs)
        else:
            self.oct_branch.attention = get_attention_module(attention_type, single_feature_dim, **attention_kwargs)
            self.cfp_branch.attention = get_attention_module(attention_type, single_feature_dim, **attention_kwargs)

        
        if use_dgl:
            if not DGL_AVAILABLE:
                raise ImportError("❌ DGL fusion module not available. Please try again after placing fusion_modules_dgl.py or close --use_dgl.")
            if fusion_type == 'concat':
                self.fusion_module = ConcatFusion_DGL(input_dim=single_feature_dim * 2, output_dim=num_classes)
            else:
                raise ValueError(f"Only concat is currently supported in DGL mode. Received: {fusion_type}")
        else:
            if fusion_type == 'concat':
                self.fusion_module = ConcatFusion(single_feature_dim)
            else:
                raise ValueError(f"Unknown fusion type: {fusion_type}")
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        if not self.use_dgl:
            self.fc = nn.Linear(fused_feature_dim, num_classes)
        self.proj = nn.Conv2d(single_feature_dim, single_feature_dim, kernel_size=1)

        if self.multi_task and not self.use_dgl:
            self.fc_oct = nn.Linear(single_feature_dim, num_classes)  
            self.fc_cfp = nn.Linear(single_feature_dim, num_classes)  
            
            nn.init.normal_(self.fc_oct.weight, std=0.01)
            nn.init.zeros_(self.fc_oct.bias)
            nn.init.normal_(self.fc_cfp.weight, std=0.01)
            nn.init.zeros_(self.fc_cfp.bias)
        
        if not self.use_dgl:
            nn.init.normal_(self.fc.weight, std=0.01)
            nn.init.zeros_(self.fc.bias)
    
    def _create_resnet_branch(self, block, layers, pretrained):
        
        resnet_branch = nn.Module()
        
        resnet_branch.inplanes = 64
        resnet_branch.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        resnet_branch.bn1 = nn.BatchNorm2d(64)
        resnet_branch.relu = nn.ReLU(inplace=True)
        resnet_branch.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        def _make_layer(module, block, planes, blocks, stride=1):
            downsample = None
            if stride != 1 or module.inplanes != planes * block.expansion:
                downsample = nn.Sequential(
                    nn.Conv2d(module.inplanes, planes * block.expansion,
                              kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes * block.expansion),
                )

            layers_list = []
            layers_list.append(block(module.inplanes, planes, stride, downsample))
            module.inplanes = planes * block.expansion
            for i in range(1, blocks):
                layers_list.append(block(module.inplanes, planes))

            return nn.Sequential(*layers_list)
        
        resnet_branch.layer1 = _make_layer(resnet_branch, block, 64, layers[0])
        resnet_branch.layer2 = _make_layer(resnet_branch, block, 128, layers[1], stride=2)
        resnet_branch.layer3 = _make_layer(resnet_branch, block, 256, layers[2], stride=2)
        resnet_branch.layer4 = _make_layer(resnet_branch, block, 512, layers[3], stride=2)
        
        for m in resnet_branch.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
        
        if pretrained:
            self._load_pretrained_weights(resnet_branch, layers, block)
        
        return resnet_branch
    
    def _load_pretrained_weights(self, branch, layers, block):
        try:
            from torch.utils import model_zoo
            
            if layers == [2, 2, 2, 2]:  
                pretrained_dict = model_zoo.load_url('https://download.pytorch.org/models/resnet18-5c106cde.pth')
            elif layers == [3, 4, 6, 3] and block == BasicBlock:  
                pretrained_dict = model_zoo.load_url('https://download.pytorch.org/models/resnet34-333f7ec4.pth')
            elif layers == [3, 4, 6, 3] and block == Bottleneck:  
                pretrained_dict = model_zoo.load_url('https://download.pytorch.org/models/resnet50-19c8e357.pth')
            elif layers == [3, 4, 23, 3]: 
                pretrained_dict = model_zoo.load_url('https://download.pytorch.org/models/resnet101-5d3b4d8f.pth')
            elif layers == [3, 8, 36, 3]:  
                pretrained_dict = model_zoo.load_url('https://download.pytorch.org/models/resnet152-b121ed2d.pth')
            else:
                print(f"No pretrained weights available for this configuration: {layers}")
                return
            
            branch_dict = branch.state_dict()
            
            pretrained_dict = {k: v for k, v in pretrained_dict.items() 
                              if k in branch_dict and branch_dict[k].shape == v.shape}
            branch_dict.update(pretrained_dict)
            branch.load_state_dict(branch_dict)
            
            print(f"Successfully loaded pretrained weights for ResNet{sum(layers)*2 if block == BasicBlock else sum(layers)*3}")
            
        except Exception as e:
            print(f"Failed to load pretrained weights: {e}")
    
    def _forward_branch(self, branch, x):
        x = branch.conv1(x)
        x = branch.bn1(x)
        x = branch.relu(x)
        x = branch.maxpool(x)

        x = branch.layer1(x)
        x = branch.layer2(x)
        x = branch.layer3(x)
        x = branch.layer4(x)
        
        if hasattr(branch, 'attention') and branch.attention is not None:
            x = branch.attention(x) + x
        
        return x
    

    def _forward_branch_multiscale(self, branch, x):
        
        multi_scale_features = {}
        
        x = branch.conv1(x)
        x = branch.bn1(x)
        x = branch.relu(x)
        x = branch.maxpool(x)
        
        # Layer 1
        x = branch.layer1(x)
        multi_scale_features[1] = x
        
        # Layer 2
        x = branch.layer2(x)
        multi_scale_features[2] = x
        
        # Layer 3
        x = branch.layer3(x)
        multi_scale_features[3] = x
        
        # Layer 4
        x = branch.layer4(x)
        multi_scale_features[4] = x
        
        if hasattr(branch, 'attention') and branch.attention is not None:
            x = branch.attention(x) + x
        
        return multi_scale_features, x
    
    def get_multiscale_features(self, oct_input, cfp_input):
       
        multi_scale_features_oct, oct_features = self._forward_branch_multiscale(self.oct_branch, oct_input)
        multi_scale_features_cfp, cfp_features = self._forward_branch_multiscale(self.cfp_branch, cfp_input)
        
        if hasattr(self, 'dual_modal_attention') and self.dual_modal_attention is not None:
            if self.attention_type in ['dual_modal_non_local', 'cross_modal_non_local']:
                oct_features, cfp_features = self.dual_modal_attention(oct_features, cfp_features)
        
        return multi_scale_features_oct, multi_scale_features_cfp, oct_features, cfp_features
    
    def get_features(self, oct_input, cfp_input):
        
        oct_features = self._forward_branch(self.oct_branch, oct_input)
        cfp_features = self._forward_branch(self.cfp_branch, cfp_input)
        
        if hasattr(self, 'dual_modal_attention') and self.dual_modal_attention is not None:
            if self.attention_type in ['dual_modal_non_local', 'cross_modal_non_local']:
                oct_features, cfp_features = self.dual_modal_attention(oct_features, cfp_features)
        
        return oct_features, cfp_features
    
    
    def forward(self, oct_input, cfp_input):
        
        oct_features = self._forward_branch(self.oct_branch, oct_input)  # [B, feature_dim, H', W']
        cfp_features = self._forward_branch(self.cfp_branch, cfp_input)  # [B, feature_dim, H', W']
        
        if hasattr(self, 'dual_modal_attention') and self.dual_modal_attention is not None:
            if self.attention_type in ['dual_modal_non_local', 'cross_modal_non_local']:
                oct_features, cfp_features = self.dual_modal_attention(oct_features, cfp_features)
        
        if self.use_dgl:
            pooled_oct = self.avgpool(oct_features).flatten(1)
            pooled_cfp = self.avgpool(cfp_features).flatten(1)
            result = self.fusion_module(pooled_oct, pooled_cfp)
            if self.multi_task:
                if isinstance(result, tuple) and len(result) == 3:
                    oct_logits, cfp_logits, fusion_logits = result  # (oct, cfp, fusion)
                    return fusion_logits, oct_logits, cfp_logits
                else:
                    print("⚠️ DGL fusion module should return triples under multi_task")
                    return result, None, None
            else:
                if isinstance(result, tuple):
                    return result[-1]
                return result

        fused_oct_features, fused_cfp_features = self.fusion_module(oct_features, cfp_features)
        fused_features = torch.cat([fused_oct_features, fused_cfp_features], dim=1)
        pooled_fused_features = self.avgpool(fused_features).flatten(1)
        fusion_logits = self.fc(pooled_fused_features)
        
        if self.multi_task:
            
            pooled_fused_oct_features = self.avgpool(fused_oct_features).flatten(1)  # [B, single_feature_dim]
            pooled_fused_cfp_features = self.avgpool(fused_cfp_features).flatten(1)  # [B, single_feature_dim]
            
            fusion_logits = self.fc(torch.cat([pooled_fused_oct_features, pooled_fused_cfp_features], dim=1))
            
            oct_logits = self.fc_oct(pooled_fused_oct_features)
            cfp_logits = self.fc_cfp(pooled_fused_cfp_features)
            
            if self.feature_extracting:
                if self.heatmap:
                    return (pooled_fused_features, pooled_fused_oct_features, pooled_fused_cfp_features), fused_features
                else:
                    return pooled_fused_features, pooled_fused_oct_features, pooled_fused_cfp_features
            else:
                if self.heatmap:
                    return (fusion_logits, oct_logits, cfp_logits), fused_features
                else:
                    return fusion_logits, oct_logits, cfp_logits
        else:
            if self.feature_extracting:
                if self.heatmap:
                    return pooled_fused_features, fused_features
                else:
                    return pooled_fused_features
            else:
                if self.heatmap:
                    return fusion_logits, fused_features
                else:
                    return fusion_logits
    
    def get_cross_attention_maps(self, oct_input, cfp_input):

        oct_features = self._forward_branch(self.oct_branch, oct_input)
        cfp_features = self._forward_branch(self.cfp_branch, cfp_input)
        
        if hasattr(self, 'dual_modal_attention') and self.dual_modal_attention is not None:
             if self.attention_type in ['dual_modal_non_local', 'cross_modal_non_local']:
                  _, _, oct_attn, cfp_attn = self.dual_modal_attention(oct_features, cfp_features, return_attn=True)
                  return oct_attn, cfp_attn
        
        print("The ⚠️ model does not use the bimodal attention module and cannot obtain the attention map")
        return None, None


def dual_branch_resnet18(num_classes=4, fusion_type='concat', pretrained=True, multi_task=False, use_dgl=False, **kwargs):
    return DualBranchFusionResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes,
                                  fusion_type=fusion_type, pretrained=pretrained,
                                  multi_task=multi_task, use_dgl=use_dgl, **kwargs)

def dual_branch_resnet34(num_classes=4, fusion_type='concat', pretrained=True, multi_task=False, use_dgl=False, **kwargs):
    return DualBranchFusionResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes,
                                  fusion_type=fusion_type, pretrained=pretrained,
                                  multi_task=multi_task, use_dgl=use_dgl, **kwargs)

def dual_branch_resnet50(num_classes=4, fusion_type='concat', pretrained=True, multi_task=False, use_dgl=False, **kwargs):
    return DualBranchFusionResNet(Bottleneck, [3, 4, 6, 3], num_classes=num_classes,
                                  fusion_type=fusion_type, pretrained=pretrained,
                                  multi_task=multi_task, use_dgl=use_dgl, **kwargs)


