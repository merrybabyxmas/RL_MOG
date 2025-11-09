import torch 
import torch.nn as nn





"""
1. policy net 구축 - sample(training 용), greedy action(추론용) 구축 
2. Q network 구축 
3. trainint strategy - Q strategy , policy strategy 2개 구축 
4. buffer 구축 
5. dataset, dataloader 
6. 학습 진행 
"""

class AttentionLayer(nn.Module):
    def __init__(self, d_domain:int, d_model:int):
        # 기초가 되는 attention layer. 기존의 어텐션이 (d_model, d_model)의 가중치를 만든 것과는 다르게, 우리는 도메인 별 dimension이 다를 수 있기 때문에 (d_domain, d_model)의 weight를 만듬.
        pass
    def forward(self, x):
        # init에서 정의한 attention 연산 수행 
        pass
        
        
class AttentionBlock(nn.module):
    def __init__(self, n_layers : int, d_domain:int, d_model:int, model : AttentionLayer):
        self.n_layers = n_layers
        self.first_model = model(d_domain, d_model)
        self.main_model = model(d_model, d_model)
        self.d_domain = d_domain
        self.d_model = d_model
    def forward(self, x):
        for i in range(self.n_layers):
            if (i==0):
                x = self.first_model(x)
            else:
                x = self.main_model(x)
        return x
            
        
class ActionEmbeddings(nn.Module):
    def __init__(self, n_dist:int, n_actions:int):
        """
        이 임베딩은 새로운 개념의 gaussian mixture pdf임. 
        기존의 pdf는 몇가지 기초 조건들이 존재함.
            1. 그 전체 합이 1이 될 것. 
            2. 모든 원소가 0보다 클 것 
            3. 모든 원소가 1보다는 작을 것 
        내가 새롭게 재안하는 density function 은 이 pdf와 차이점과 공통점이 있음 
            1. 그 전체 합이 1인것은 동일함 
            2. 모든 원소는 n_dist 는 짝수여야함. 그래서 k 개의 양의 gaussian distribution, 2개의 음의 gaussian distribution을 가짐. 
            3. 전체 mixture density는 k개의 positive gaussian dist, k개의 negative gaussian dist가 합쳐져 결국 그 합이 1이 되는 것임
            4. 따라서 기존의 pdf는 [0,1] 사이의 값을 가졌지만 나의 mixture density의 모든 density는 [-1,1] 사이여야 함.
            5. 하나의 mixture density가 결국 2k개의 gaussian dist로 이루어졌다고 했을 때에 이들의 크기는 alpha1, alpha2,,,alpha_k,beta1,beta2,,,,,beta_k로 정해짐. (alpha = positive dist 기호, beta = negative dist 기호)
            5.1. 결국 이 mixture density도 그 총합은 1이 되어야 함. 따라서 (alph1 +,,,+ alpha_k) = (beta1+,,,+beta_k) = 1이 되어야 함.(아니라면 아니라고 말해) 
            6. 하나의 gaussian distribution에 대해서 그 분포가 가지는 차원은 (2 * #Action) + 1 임. ex) action이 2개라면, 하나의 dist당 (mean(action1), mean(action2), var(action1), var(action2), alpha1)을 가지기 때문임.
            7. 따라서 (n_dist, 2*n_actions + 1) 의 임베딩을 만들면 이는 전체 action에의 mixture density를 표현할 수 있는 것임. 
        이러한 제약조건들 및 특성들을 체크한 후 적절하게 embedding을 생성
        """


class PolicyNetwork(nn.Module):
    def __init__(self, cfg):
        self._cfg = cfg # policy 관련 config 가져오기
        self._init_module()
        
    def _init_module(self):
        """
        - self._cfg 에서 정의한 n_layers 만큼 attention block 생성.
        - input -> model -> output
            state info : (#agent, obs_dim) -> self attention -> S(#agent, d_model)
            action embeddings : (#dist, 2*#A +1) -> self attention -> A(#dist, d_model)
            S & A -> cross attention -> A'(#dist, d_model) 
            A' -> proj(d_model, 2#A +1) -> out(#dist, 2* #A +1)
        """ 
        self.state_attn = AttentionBlock(self.cfg.n_layers, self.cfg.state_dim, self.cfg.model_dim)
        self.action_attn = AttentionBlock(self.cfg.n_layers, self.cfg.action_dim, self.cfg.model_dim)
        self.action_embeddings = ActionEmbeddings(n_dist= self.cfg.n_dist, n_actions=self.cfg.action_dim*2+1)
        self.state_action_attn = CrossAttentionBlock(self.cfg_crossattn_layers, self.cfg.model_dim)
        self.proj = ActionProj(in_dim = self.cfg_model_dim, out_dim = self.cfg.action_dim*2+1)
        
        
    def forward(self, x):
        """
        x: state_info (# agent, obs_dim)
            state info : (#agent, obs_dim) -> self attention -> S(#agent, d_model)
            action embeddings : (#dist, 2*#A +1) -> self attention -> A(#dist, d_model)
            S & A -> cross attention -> A'(#dist, d_model) 
            A' -> proj(d_model, 2#A +1) -> out(#dist, 2* #A +1)
            ** 위의 순서대로 모델 진행 
        """
        
    def sample_action(self):
        """
        forward를 진행하면 모델에서 out(#dist, 2* #A +1)가 나오게 된다 {2 * (number of actions) + 1} 중 1은 각 gaussain distribution의 크기인 alpha or beta이다.
        여기에서 beta는 negative distribution에 대한 기호이기 때문에 무시하고, alpha들을 고려해서 샘플링을 진행한다. 
        sampling 방식은 기존의 gmm 샘플링 방식대로 진행 : [alpha1,,,alpha_k가 있을 때, 이 중 각각의 확률을 고려하여 mean + var * N, N ~ N(0,1)]  
        output shape : (B, 2 * (number of actions))
        """
        
    def greedy_action(self):
        """
        모델의 output이 전체 action분포의 density function이기 때문에 이 중에서 가장 그  density가 높은 부분의 action을 추출함.
        """
        pass
    def save_ckpt(self):
        # self.cfg에 save_dir
        pass
    def load_ckpt(self):
        pass
        
        
        
class Qnetwork(nn.module):
    def __init__(self, cfg):
        self._cfg = cfg 
        self.init_module()
        
    def init_module(self):
        # 일반적인 sac에서의 모듈 생성 
        pass
    def save_ckpt(self):
        # self.cfg에 save_dir
        pass
    def load_ckpt(self):
        pass
    
from torchrl.data import ReplayBuffer
## replaybuffer는 torchrl에서 임포트 

import ABC
class TrainingStrategy(ABC):
    def compute_loss(true,pred **kwargs)


class PolicyTrainingStrategy(TrainingStrategy):
    def compute_loss(true, pred):
        # sac policy update 수식
        
        
class QTrainingStrategy(TrainingStrategy):
    def compute_loss(true, pred):
        # Q func update 수식
    




class AntDataset(Dataset):
    def __init__(self, cfg):
        self._cfg = cfg
        # 만약 cfg.dataset_dir에 원하는 이름 혹은 양식의 데이터가 없다면 데이터를 다운로드. 기본 데이터는 ant-random, medium, full_replay, expert중에서 하나 사용
        
def train():
    # 위의 정보들을 활용해서 모델 학습 및 best model 저장 및 validation 진행. 학습은 ant_random -> expert까지 차례대로 진행하고, 각 데이터셋이 끝나면 모델및 평가결과등등은 별도의 디렉토리에 저장하도록 
    # 그리고 각 에포크를 돌면서 학습데이터를 준비할 때마다 buffer에 있는 (s,a,r,s')에 multi level noise(학습 초반에는 noise를 크게, 갈수록 noise를 줄여주기) 를 넣어주면서 pdf 가 안정적으로 학습될 수 있도록
