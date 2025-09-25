import numpy as np
from scipy.stats import multivariate_normal


import numpy as np
from scipy.special import hermite
from scipy.optimize import root, least_squares
from math import comb


GAUSSIAN = 0
HOMOGENEOUS = 1
HETEROGENEOUS = 2
COVARIATE = 3

class GaussianMixture:
    # np.random.seed(42)

    def __init__(self, D, Nm, option=HOMOGENEOUS, mu_range=None, std_cap=None):
        self.rng = np.random.default_rng()

        self.D = D
        self.Nm = Nm
        self.epsilon = 1e-6
        self.option = option
        if option == COVARIATE:
            self.means = self.rng.uniform(-mu_range, mu_range, size=(Nm, D))
            
            # 공분산 행렬 생성 벡터화
            A = self.rng.standard_normal(size=(Nm, D, D))
            Q, _ = np.linalg.qr(A)
            
            std_diag = self.rng.uniform(self.epsilon, std_cap, size=(Nm, D))
            eigenvals = std_diag**2
            # np.einsum을 사용하여 배치 대각 행렬 곱셈 수행
            self.variances = Q @ (np.eye(D) * eigenvals[:, np.newaxis, :]) @ np.transpose(Q, (0, 2, 1))

            self.weights = self.rng.random(Nm)
            self.weights /= self.weights.sum()

        else:
            self.means = self.rng.uniform(-mu_range, mu_range, size=(Nm, D))
            if option == HOMOGENEOUS:
                stds = np.ones((Nm, D))
                self.variances = stds**2
            elif option == HETEROGENEOUS:
                stds = self.rng.uniform(self.epsilon, std_cap, size=(Nm, D))
                self.variances = stds**2
            
            self.weights = self.rng.random((Nm, D))
            self.weights /= self.weights.sum(axis=0, keepdims=True)
            # Gumbel-Max 트릭을 위해 로그 가중치 미리 계산
            self.log_weights = np.log(self.weights)

    def _build_alias_table(self):
        """모든 차원을 한 번에 벡터화 처리"""
        if hasattr(self, '_alias_table'):
            return
        
        # 모든 차원의 alias table을 한 번에 구축
        prob = self.weights * self.Nm  # (Nm, D)
        alias = np.tile(np.arange(self.Nm)[:, None], (1, self.D))  # (Nm, D)
        
        # 벡터화된 alias 구성 (간단한 버전)
        for _ in range(self.Nm):  # 최대 Nm번 반복
            small_mask = prob < 1.0
            large_mask = prob >= 1.0
            
            if not np.any(small_mask) or not np.any(large_mask):
                break
                
            # 각 차원별로 small/large 찾기
            small_idx = np.argmax(small_mask, axis=0)  # (D,)
            large_idx = np.argmax(large_mask, axis=0)  # (D,)
            
            # 유효한 차원만 처리
            valid_dims = small_mask[small_idx, np.arange(self.D)] & large_mask[large_idx, np.arange(self.D)]
            
            if not np.any(valid_dims):
                break
                
            # 벡터화된 업데이트
            alias[small_idx, np.arange(self.D)] = np.where(valid_dims, large_idx, alias[small_idx, np.arange(self.D)])
            prob[large_idx, np.arange(self.D)] += np.where(valid_dims, prob[small_idx, np.arange(self.D)] - 1.0, 0)
        
        self._alias_table = alias
        self._prob_table = prob


    def sample(self, P):
        if self.option != COVARIATE:
        
            self._build_alias_table()
            
            # 완전 벡터화된 샘플링
            indices = self.rng.integers(0, self.Nm, size=(P, self.D))
            probs = self.rng.uniform(size=(P, self.D))
            
            # 한 번에 모든 차원 처리
            selected_probs = self._prob_table[indices, np.arange(self.D)]
            mask = probs < selected_probs
            
            alias_indices = self._alias_table[indices, np.arange(self.D)]
            components = np.where(mask, indices, alias_indices)
            
            selected_means = self.means[components, np.arange(self.D)]
            selected_variances = self.variances[components, np.arange(self.D)]
            
            return self.rng.normal(loc=selected_means, scale=np.sqrt(selected_variances))

        else:
            # 메모리 효율적인 배치 처리
            batch_size = min(1000, P)  # 배치 크기 조정 가능
            samples = np.zeros((P, self.D))
            
            for start_idx in range(0, P, batch_size):
                end_idx = min(start_idx + batch_size, P)
                current_batch_size = end_idx - start_idx
                
                # 배치별로 컴포넌트 선택
                component_choices = self.rng.choice(self.Nm, size=current_batch_size, p=self.weights)
                
                # 배치 내에서 각 샘플 개별 처리 (메모리 절약)
                for i, component_idx in enumerate(component_choices):
                    mean = self.means[component_idx]
                    cov = self.variances[component_idx]
                    
                    try:
                        # Cholesky 분해
                        L = np.linalg.cholesky(cov)
                        z = self.rng.standard_normal(size=self.D)
                        samples[start_idx + i] = mean + L @ z
                    except np.linalg.LinAlgError:
                        # Cholesky 실패시 eigenvalue 분해 사용
                        eigenvals, eigenvecs = np.linalg.eigh(cov)
                        eigenvals = np.maximum(eigenvals, 1e-12)  # 수치 안정성
                        sqrt_eigenvals = np.sqrt(eigenvals)
                        z = self.rng.standard_normal(size=self.D)
                        samples[start_idx + i] = mean + eigenvecs @ (sqrt_eigenvals * z)
                
                # 메모리 정리 (선택사항)
                if start_idx % (batch_size * 10) == 0:
                    import gc
                    gc.collect()

        return samples

    def standardized_sample(self, P):
        # 기존 메서드를 호출하여 평균 및 분산 계산
        gm_mean = self.dim_means().squeeze()
        gm_var = self.dim_variances().squeeze()
        gm_std = np.sqrt(gm_var)
        
        X = self.sample(P)
        Z = (X - gm_mean) / gm_std
        return Z
    
    def dim_means(self):
        if self.option != COVARIATE:
            return np.sum(self.means * self.weights, axis=0, keepdims=True)
        else:
            return np.sum(self.weights[:, np.newaxis] * self.means, axis=0, keepdims=True)

    def dim_variances(self):
        if self.option != COVARIATE:
            return np.sum(self.weights * (self.variances + self.means**2), axis=0, keepdims=True) - np.sum(self.means * self.weights, axis=0, keepdims=True)**2
        else:
            e_xxT = np.sum(
                self.weights[:, np.newaxis, np.newaxis] * (self.variances + np.einsum('...i,...j->...ij', self.means, self.means)),
                axis=0
            )
            gm_mean = self.dim_means().squeeze()
            gm_cov = e_xxT - np.outer(gm_mean, gm_mean)
            return np.diag(gm_cov)
    