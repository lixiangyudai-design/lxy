import os
import sys
import copy
import time
import torch
import random
import argparse
import numpy as np
import torch.nn.functional as F
from models import save_model, load_two_stream_model, load_single_stream_model
from models.attention_comparison import dual_branch_resnet18, dual_branch_resnet34, dual_branch_resnet50
from data.DataLoaders import MultiDataLoader, FundusDataLoader, OctDataLoader
from utils import AverageMeter, load_config, splitprint, runid_checker, predict_dataloader, batch_eval


def project_conflicting_gradients(model, fusion_grads, unimodal_grads):

    for name, param in model.named_parameters():
        if name in fusion_grads and name in unimodal_grads:
            g_fusion = fusion_grads[name]
            g_unimodal = unimodal_grads[name]
            
            if g_fusion is None or g_unimodal is None:
                continue
                
            g_f_flat = g_fusion.view(-1)
            g_u_flat = g_unimodal.view(-1)
            
            dot_product = torch.dot(g_f_flat, g_u_flat)
            
            if dot_product < 0:
                norm_sq = torch.dot(g_f_flat, g_f_flat)
                if norm_sq > 1e-8:
                    projection = (dot_product / norm_sq) * g_fusion
                    unimodal_grads[name] = g_unimodal - projection


def set_random_seed(seed=42):
    
    random.seed(seed)
    
    np.random.seed(seed)
    
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) 

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        

    os.environ['PYTHONHASHSEED'] = str(seed)

    def worker_init_fn(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    
    return worker_init_fn

class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.early_stop = False
        
        if mode == 'max':
            self.is_better = lambda current, best: current > best + min_delta
        else:
            self.is_better = lambda current, best: current < best - min_delta
    
    def __call__(self, current_score):
        
        if self.best_score is None:
            self.best_score = current_score
        elif self.is_better(current_score, self.best_score):
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop

def adjust_learning_rate(optimizer, optim_params):
    optim_params['lr'] *= 0.5
    print('learning rate:', optim_params['lr'])
    for param_group in optimizer.param_groups:
        param_group['lr'] = optim_params['lr']
    if optim_params['lr'] < optim_params['lr_min']:
        return True
    else:
        return False

def load_fusion_comparison_model(configs, device, checkpoint=None, fusion_type="cross_attention", multi_task=False, 
                                attention_type="none", attention_kwargs=None, use_dgl=False):
    if hasattr(configs, 'resnet_type'):
        resnet_type = configs.resnet_type
    else:
        resnet_type = 'resnet18'
    
    if attention_kwargs is None:
        attention_kwargs = {}
    
    model_class = {
        'resnet18': dual_branch_resnet18,
        'resnet34': dual_branch_resnet34,
        'resnet50': dual_branch_resnet50
    }.get(resnet_type, dual_branch_resnet18)
    
    model = model_class(
        num_classes=configs.cls_num,
        fusion_type=fusion_type,
        pretrained=True,
        multi_task=multi_task,
        attention_type=attention_type,
        attention_kwargs=attention_kwargs,
        use_dgl=use_dgl
    )
    
    if checkpoint is not None and os.path.exists(checkpoint):
        print(f"Loading the model from the checkpoint: {checkpoint}")
        checkpoint_data = torch.load(checkpoint, map_location=device)
        state_dict = checkpoint_data['model_state_dict'] if 'model_state_dict' in checkpoint_data else checkpoint_data
        try:
            model.load_state_dict(state_dict, strict=False)
            print("✅ The checkpoint weights were loaded successfully")
        except Exception as e:
            print(f"⚠️ There was a problem loading the checkpoint: {e}")
    
    model = model.to(device)
    return model

def select_dataloader(modality):
    if modality == "mm": return MultiDataLoader
    elif modality == "cfp": return FundusDataLoader
    elif modality == "oct": return OctDataLoader
    return None

def validate(model, val_loader, selected_metric, device, cls_num, net_name="mm-model", verbose=False):
    predicts, scores, expects = predict_dataloader(model, val_loader, device, net_name, if_test=False)
    results = batch_eval(predicts, expects, cls_num, verbose)
    return results["overall"][selected_metric]


def validate_with_metrics(model, val_loader, device, cls_num, net_name="mm-model", verbose=False):
    predicts, scores, expects = predict_dataloader(model, val_loader, device, net_name, if_test=False)
    return batch_eval(predicts, expects, cls_num, verbose)

def parse_args():
    parser = argparse.ArgumentParser(description="training")
    parser.add_argument("--train_collection", type=str, required=True, help="train collection path")
    parser.add_argument("--syn_collection", default="", type=str, help="syn collection path")
    parser.add_argument("--val_collection", type=str, required=True, help="val collection path")
    parser.add_argument("--print_freq", default=20, type=int, help="print frequent")
    parser.add_argument("--model_configs", type=str, required=True, help="model config file")
    parser.add_argument("--run_id", default=0, type=int, help="run_id")
    parser.add_argument("--device", default=0, type=str, help="cuda:n or cpu")
    parser.add_argument("--num_workers", default=4, type=int, help="num_workers")
    parser.add_argument("--overwrite", action="store_true", help="overwrite")
    parser.add_argument("--checkpoint", default=None, type=str, help="checkpoint path")
    
    parser.add_argument("--dropout_rate", type=float, default=0.0, help="Dropout rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--early_stop_patience", type=int, default=20, help="Early stop patience")
    parser.add_argument("--early_stop_min_delta", type=float, default=0.0001, help="Early stop delta")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    parser.add_argument("--multi_task", action="store_true", help="Enable multi-task learning")
    parser.add_argument("--loss_weight_fusion", type=float, default=1.0, help="Fusion loss weight")
    parser.add_argument("--loss_weight_oct", type=float, default=0.5, help="OCT loss weight")
    parser.add_argument("--loss_weight_cfp", type=float, default=0.5, help="CFP loss weight")
    
    parser.add_argument("--use_dgl", action="store_true", help="Enable DGL")
    parser.add_argument("--dgl_alpha", type=float, default=4.0, help="DGL alpha")
    parser.add_argument("--dgl_protect_attention", action="store_true", help="Protect attention module in DGL")
    
    parser.add_argument("--use_cagp", action="store_true", help="🆕 Enable conflict-aware gradient projection (Conflict-Aware Gradient Projection)")
    
    parser.add_argument("--attention_type", type=str, default="none", help="Attention type")
    parser.add_argument("--nonlocal_reduction", type=int, default=2, help="Reduction ratio")
    parser.add_argument("--nonlocal_mode", type=str, default="embedded_gaussian", help="Non-local mode")
    parser.add_argument("--dual_cross_modal_ratio", type=float, default=0.3, help="Cross modal ratio")
    parser.add_argument("--adaptive_num_scales", type=int, default=3, help="Num scales")
    parser.add_argument("--sparsified_ratio", type=float, default=0.3, help="Sparsity ratio")
    
    args = parser.parse_args()
    return args


def main(opts):
    worker_init_fn = set_random_seed(opts.seed)
    configs = load_config(opts.model_configs)
    splitprint()
    device = torch.device("cuda:{}".format(opts.device) if (torch.cuda.is_available() and opts.device != "cpu") else "cpu")

    data_initializer = select_dataloader(configs.modality)(opts, configs)
    train_loader, val_loader = data_initializer.get_training_dataloader()
    
    if hasattr(train_loader, 'worker_init_fn'): train_loader.worker_init_fn = worker_init_fn
    if hasattr(val_loader, 'worker_init_fn'): val_loader.worker_init_fn = worker_init_fn

    attention_kwargs = {}
    if opts.attention_type != 'none':
        attention_kwargs['reduction'] = opts.nonlocal_reduction
        if opts.attention_type == 'non_local': attention_kwargs['mode'] = opts.nonlocal_mode
        elif opts.attention_type == 'dual_modal_non_local':
            attention_kwargs['cross_modal_ratio'] = opts.dual_cross_modal_ratio
    
    if getattr(configs, "modality", "mm") in ["cfp", "oct"]:
        model = load_single_stream_model(configs, device, checkpoint=opts.checkpoint)
    else:
        model = load_fusion_comparison_model(configs,device,opts.checkpoint,"concat",opts.multi_task,
            opts.attention_type,attention_kwargs,use_dgl=opts.use_dgl)

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=opts.label_smoothing)
        
    if configs.train_params["optimizer"] == "sgd":
        optimizer_params = configs.train_params["sgd"]
        weight_decay = opts.weight_decay if opts.weight_decay > 0 else optimizer_params.get("weight_decay",1e-4)
        optimizer = torch.optim.SGD(model.parameters(), lr=optimizer_params["lr"],
                                    momentum=optimizer_params["momentum"],
                                    weight_decay=weight_decay)

    early_stopping = EarlyStopping(patience=opts.early_stop_patience, min_delta=opts.early_stop_min_delta)
    
    print(f"-DGL status: {' enabled 'if opts.use_dgl else' Not enabled '}")
    if opts.use_dgl:
        print(f"  - Alpha: {opts.dgl_alpha}")
        print(f"  - Attention protection: {opts.dgl_protect_attention}")
        
    print(f"- 🆕 Conflict Gradient Projection (CAGP): {'Enabled' if opts.use_cagp else 'Disabled'}")
    
    best_metric = 0
    best_model_wts = copy.deepcopy(model.state_dict())
    best_epoch = 0
    tolerance = 0
    
    start_time = time.time()
    
    for epoch in range(configs.train_params["max_epoch"]):
        if epoch == 0:
            model.eval()
            _ = validate(
                model,
                val_loader,
                configs.train_params["best_metric"],
                device,
                configs.cls_num,
                net_name=configs.net_name,
                verbose=not configs.if_syn,
            )

        splitprint()
        print('Epoch {}/{}'.format(epoch + 1, configs.train_params["max_epoch"]))

        model.train()

        batch_time = AverageMeter()  
        data_time = AverageMeter()   
        losses = AverageMeter()      
        end = time.time()           
        
        for i, (inputs, labels_onehot, imagenames) in enumerate(train_loader):
            data_time.update(time.time() - end) 

            labels = torch.from_numpy(np.argmax(labels_onehot.cpu().numpy(), axis=1).astype(np.int64)).to(device)
            optimizer.zero_grad()
            
            inputs_size = 0
            
            if getattr(configs, "modality", "mm") == "mm":
                outputs = model(inputs[0].to(device), inputs[1].to(device))
                inputs_size = inputs[0].size(0)
                
                if opts.multi_task and hasattr(model, 'multi_task') and model.multi_task:
                    fusion_logits, oct_logits, cfp_logits = outputs
                    
                    fusion_loss = criterion(fusion_logits, labels)
                    oct_loss = criterion(oct_logits, labels)
                    cfp_loss = criterion(cfp_logits, labels)
                    
                  
                    if opts.use_dgl:
                        
                        unimodal_total_loss = opts.dgl_alpha * (oct_loss + cfp_loss)
                        
                            
                        unimodal_total_loss.backward()
                        
                        unimodal_grads = {}
                        if opts.use_cagp:
                            for name, param in model.named_parameters():
                                if param.grad is not None:
                                    unimodal_grads[name] = param.grad.clone()
                                    param.grad.zero_() 
                        
                        if not opts.use_cagp:
                            if hasattr(model, 'fusion_module'):
                                for name, param in model.named_parameters():
                                    if param.grad is not None and 'fusion_module' in name:
                                        if opts.dgl_protect_attention and ('attention' in name or 'dual_modal' in name):
                                            continue
                                        param.grad.zero_()
                        
                        fusion_loss.backward()

                        if opts.use_cagp:
                            fusion_grads = {}
                            for name, param in model.named_parameters():
                                if param.grad is not None:
                                    fusion_grads[name] = param.grad.clone()
                            
                            project_conflicting_gradients(model, fusion_grads, unimodal_grads)
                            
                            for name, param in model.named_parameters():
                                if name in unimodal_grads:
                                    
                                    param.grad = fusion_grads[name] + unimodal_grads[name]

                                    if 'fusion_module' in name:
                                        if not (opts.dgl_protect_attention and ('attention' in name or 'dual_modal' in name)):
                                            param.grad = fusion_grads[name] 
                        
                        loss = fusion_loss 
                        
                    else:
                        loss = fusion_loss 
                        loss.backward()
                else:
                    loss = criterion(outputs, labels)
                    loss.backward()
            else:
                outputs = model(inputs.to(device))
                inputs_size = inputs.size(0)
                loss = criterion(outputs, labels)
                loss.backward()
            
            optimizer.step()
            
            losses.update(loss, inputs_size)           
            batch_time.update(time.time() - end)       
            end = time.time()                          
            
            if i % opts.print_freq == 0:
                print('Epoch: [{0}][{1}/{2}]\t'
                      'Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t'
                      'Data {data_time.val:.3f} ({data_time.avg:.3f})\t'
                      'Loss {loss.val:.4f} ({loss.avg:.4f})\t'.format(
                    epoch, i, len(train_loader),
                    batch_time=batch_time, data_time=data_time, loss=losses))

        model.eval()
        eval_results = validate_with_metrics(
            model,
            val_loader,
            device,
            configs.cls_num,
            net_name=configs.net_name,
            verbose=not configs.if_syn,
        )
        cur_metric = eval_results["overall"][configs.train_params["best_metric"]]

        overall = eval_results.get("overall", {})
        print(
            f"Epoch {epoch+1}: Currently, {configs.train_params['best_metric']} = {cur_metric:.4f}, and the best value is {best_metric:.4f} | "
            f"Acc={overall.get('accuracy', 0.0):.4f} "
            f"Rec={overall.get('recall', 0.0):.4f} "
            f"Pre={overall.get('precision', 0.0):.4f} "
            f"Spe={overall.get('specificity', 0.0):.4f} "
            f"Kappa={overall.get('kappa', 0.0):.4f}"
        )

        if early_stopping(cur_metric):
            print(f"Early stopping triggered! Training will be stopped at epoch {epoch + 1}.")
            print(f"There has been no improvement greater than {early_stopping.min_delta} for {early_stopping.patience} consecutive epochs.")
            break

        if cur_metric > best_metric:
            best_epoch = epoch
            best_metric = cur_metric
            best_model_wts = copy.deepcopy(model.state_dict())
            print(f"✅ Save better weights. Metric value: {best_metric:.4f}")
            tolerance = 0

        elif epoch > optimizer_params["lr_decay_start"]:
            tolerance += 1
            if tolerance % optimizer_params["tolerance_iter_num"] == 0:
                if_stop = adjust_learning_rate(optimizer, optimizer_params)
                print("best:", best_metric)
                if if_stop:
                    print("Too low learning rate, leading to premature termination of training")
                    break  

    training_time = time.time() - start_time
    save_model(best_model_wts, opts, epoch, best_metric, True, best_epoch, if_syn=configs.if_syn)

    total_epochs = epoch + 1
    early_stopped = early_stopping.early_stop
    
    print(f"\n{'='*60}")
    print("Training completed")
    print(f"{'='*60}")
    print(f"📊 Training Statistics:")
    print(f"   - Total number of rounds: {total_epochs}/{configs.train_params['max_epoch']}")
    print(f"   - Best round: {best_epoch + 1}")
    print(f"   - Best indicator: {best_metric:.4f}")
    print(f"   - Training time: {training_time:.2f}Second")
    print(f"   - Early stop trigger: {'Y' if early_stopped else 'N'}")
    if early_stopped:
        print(f"   - Reason for stopping: No improvement was observed for {early_stopping.patience} consecutive rounds.")
    print(f"{'='*60}")
    print("finish. metric value: {}".format(best_metric))

if __name__ == "__main__":
    opts = parse_args()
    main(opts)
