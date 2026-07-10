"""
改进的模型配置
使用集成学习、超参数优化和更强大的模型架构来提升预测精度
"""

import numpy as np
from sklearn.svm import SVR
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor,
    ExtraTreesRegressor,
    StackingRegressor,
    VotingRegressor
)
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.model_selection import cross_val_score, KFold
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 尝试导入XGBoost和LightGBM
try:
    from xgboost import XGBRegressor
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


# =============================================================================
# 改进的模型配置 - 针对每个指标优化的超参数
# =============================================================================

# 高性能XGBoost配置
XGBOOST_CONFIGS = {
    'high_performance': {
        'n_estimators': 500,
        'max_depth': 10,
        'learning_rate': 0.03,
        'subsample': 0.9,
        'colsample_bytree': 0.9,
        'colsample_bylevel': 0.8,
        'min_child_weight': 3,
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'random_state': 42,
        'n_jobs': 1,
    },
    'balanced': {
        'n_estimators': 300,
        'max_depth': 8,
        'learning_rate': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'n_jobs': 1,
    },
    'conservative': {
        'n_estimators': 400,
        'max_depth': 6,
        'learning_rate': 0.04,
        'subsample': 0.85,
        'colsample_bytree': 0.85,
        'min_child_weight': 5,
        'reg_alpha': 0.5,
        'reg_lambda': 2.0,
        'random_state': 42,
        'n_jobs': 1,
    }
}

# RandomForest配置
RF_CONFIGS = {
    'high_performance': {
        'n_estimators': 400,
        'max_depth': 15,
        'min_samples_split': 3,
        'min_samples_leaf': 1,
        'max_features': 0.8,
        'random_state': 42,
        'n_jobs': 1,
    },
    'balanced': {
        'n_estimators': 200,
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': 42,
        'n_jobs': 1,
    }
}

# SVR配置
SVR_CONFIGS = {
    'rbf_tuned': {
        'kernel': 'rbf',
        'C': 1000,
        'gamma': 0.01,
        'epsilon': 0.001,
    },
    'poly': {
        'kernel': 'poly',
        'degree': 3,
        'C': 100,
        'gamma': 0.1,
        'coef0': 1.0,
        'epsilon': 0.01,
    },
    'balanced': {
        'kernel': 'rbf',
        'C': 100,
        'gamma': 0.1,
        'epsilon': 0.01,
    }
}

# MLP配置
MLP_CONFIGS = {
    'deep': {
        'hidden_layer_sizes': (512, 256, 128, 64),
        'activation': 'relu',
        'solver': 'adam',
        'alpha': 0.00001,
        'batch_size': 32,
        'learning_rate': 'adaptive',
        'learning_rate_init': 0.0005,
        'max_iter': 2000,
        'early_stopping': True,
        'validation_fraction': 0.2,
        'n_iter_no_change': 50,
        'random_state': 42,
    },
    'medium': {
        'hidden_layer_sizes': (256, 128, 64),
        'activation': 'relu',
        'solver': 'adam',
        'alpha': 0.0001,
        'batch_size': 64,
        'learning_rate': 'adaptive',
        'learning_rate_init': 0.001,
        'max_iter': 1500,
        'early_stopping': True,
        'validation_fraction': 0.2,
        'random_state': 42,
    },
    'wide': {
        'hidden_layer_sizes': (1024, 512),
        'activation': 'relu',
        'solver': 'adam',
        'alpha': 0.0001,
        'batch_size': 128,
        'learning_rate': 'adaptive',
        'learning_rate_init': 0.001,
        'max_iter': 1500,
        'early_stopping': True,
        'validation_fraction': 0.2,
        'random_state': 42,
    }
}

# =============================================================================
# 集成模型配置
# =============================================================================

def create_stacking_model(base_models, final_estimator=None):
    """创建堆叠集成模型"""
    if final_estimator is None:
        final_estimator = Ridge(alpha=1.0, random_state=42)

    estimators = [(f'model_{i}', model) for i, model in enumerate(base_models)]

    return StackingRegressor(
        estimators=estimators,
        final_estimator=final_estimator,
        cv=5,
        n_jobs=1  # Windows兼容性问题
    )


def create_voting_model(base_models, weights=None):
    """创建投票集成模型"""
    estimators = [(f'model_{i}', model) for i, model in enumerate(base_models)]

    return VotingRegressor(
        estimators=estimators,
        weights=weights,
        n_jobs=-1
    )


# =============================================================================
# 针对每个任务的优化的模型候选
# =============================================================================

def get_deltaH_candidates():
    """deltaH的候选模型"""
    candidates = []

    # XGBoost (最佳基线)
    if HAS_XGBOOST:
        candidates.append({
            'model': XGBRegressor,
            'params': XGBOOST_CONFIGS['high_performance'],
            'name': 'XGBoost_HP'
        })
        candidates.append({
            'model': XGBRegressor,
            'params': XGBOOST_CONFIGS['conservative'],
            'name': 'XGBoost_Cons'
        })

    # RandomForest
    candidates.append({
        'model': RandomForestRegressor,
        'params': RF_CONFIGS['high_performance'],
        'name': 'RF_HP'
    })

    # ExtraTrees (更随机，可能更好)
    candidates.append({
        'model': ExtraTreesRegressor,
        'params': {
            'n_estimators': 400,
            'max_depth': 15,
            'min_samples_split': 3,
            'min_samples_leaf': 1,
            'max_features': 0.8,
            'random_state': 42,
            'n_jobs': 1,
        },
        'name': 'ExtraTrees'
    })

    # SVR
    candidates.append({
        'model': SVR,
        'params': SVR_CONFIGS['rbf_tuned'],
        'name': 'SVR_Tuned'
    })

    # MLP
    candidates.append({
        'model': MLPRegressor,
        'params': MLP_CONFIGS['medium'],
        'name': 'MLP_Med'
    })

    # Gradient Boosting
    candidates.append({
        'model': GradientBoostingRegressor,
        'params': {
            'n_estimators': 300,
            'max_depth': 8,
            'learning_rate': 0.05,
            'subsample': 0.8,
            'random_state': 42,
        },
        'name': 'GradientBoosting'
    })

    return candidates


def get_EC_candidates():
    """EC的候选模型"""
    candidates = []

    # RandomForest (当前最佳)
    candidates.append({
        'model': RandomForestRegressor,
        'params': {
            'n_estimators': 500,
            'max_depth': 20,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 0.7,
            'random_state': 42,
            'n_jobs': 1,
        },
        'name': 'RF_Extra'
    })

    # ExtraTrees
    candidates.append({
        'model': ExtraTreesRegressor,
        'params': {
            'n_estimators': 500,
            'max_depth': 20,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 0.7,
            'random_state': 42,
            'n_jobs': 1,
        },
        'name': 'ExtraTrees_EC'
    })

    if HAS_XGBOOST:
        candidates.append({
            'model': XGBRegressor,
            'params': XGBOOST_CONFIGS['high_performance'],
            'name': 'XGBoost_HP'
        })

    # SVR
    candidates.append({
        'model': SVR,
        'params': {
            'kernel': 'rbf',
            'C': 10000,
            'gamma': 0.001,
            'epsilon': 0.001,
        },
        'name': 'SVR_HighC'
    })

    return candidates


def get_TC_candidates():
    """TC的候选模型"""
    candidates = []

    # SVR (当前最佳)
    candidates.append({
        'model': SVR,
        'params': {
            'kernel': 'rbf',
            'C': 10000,
            'gamma': 0.001,
            'epsilon': 0.0001,
        },
        'name': 'SVR_Ultra'
    })

    candidates.append({
        'model': SVR,
        'params': {
            'kernel': 'rbf',
            'C': 1000,
            'gamma': 0.01,
            'epsilon': 0.001,
        },
        'name': 'SVR_Tuned'
    })

    if HAS_XGBOOST:
        candidates.append({
            'model': XGBRegressor,
            'params': XGBOOST_CONFIGS['high_performance'],
            'name': 'XGBoost_HP'
        })

    # RandomForest
    candidates.append({
        'model': RandomForestRegressor,
        'params': {
            'n_estimators': 500,
            'max_depth': 20,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 0.7,
            'random_state': 42,
            'n_jobs': 1,
        },
        'name': 'RF_Extra'
    })

    # MLP
    candidates.append({
        'model': MLPRegressor,
        'params': MLP_CONFIGS['deep'],
        'name': 'MLP_Deep'
    })

    return candidates


def get_ITRm_candidates():
    """ITRm的候选模型 - 小样本优化"""
    candidates = []

    # 高斯过程（极适合小样本）
    candidates.append({
        'model': GaussianProcessRegressor,
        'params': {
            'kernel': 1.0 * Matern(length_scale=1.0, nu=1.5),
            'alpha': 1e-10,
            'normalize_y': True,
            'random_state': 42,
        },
        'name': 'GP_ITRm_Matern'
    })

    candidates.append({
        'model': GaussianProcessRegressor,
        'params': {
            'kernel': 1.0 * RBF(length_scale=1.0) + 1.0 * RationalQuadratic(),
            'alpha': 1e-10,
            'normalize_y': True,
            'random_state': 42,
        },
        'name': 'GP_ITRm_Composite'
    })

    # MLP（小网络，避免过拟合）
    candidates.append({
        'model': MLPRegressor,
        'params': {
            'hidden_layer_sizes': (32, 16),  # 更小的网络
            'activation': 'relu',
            'solver': 'adam',
            'alpha': 0.1,  # 更强的正则化
            'batch_size': 4,  # 小批量
            'learning_rate': 'adaptive',
            'learning_rate_init': 0.01,
            'max_iter': 2000,
            'early_stopping': True,
            'validation_fraction': 0.25,
            'n_iter_no_change': 100,
            'random_state': 42,
        },
        'name': 'MLP_Small_ITRm'
    })

    # SVR（稳健的小样本选择）
    candidates.append({
        'model': SVR,
        'params': {
            'kernel': 'rbf',
            'C': 10000,
            'gamma': 1.0,
            'epsilon': 1e-10,
        },
        'name': 'SVR_ITRm'
    })

    return candidates


def get_ITRf_candidates():
    """ITRf的候选模型 - 小样本优化"""
    candidates = []

    # 高斯过程（极适合小样本）
    candidates.append({
        'model': GaussianProcessRegressor,
        'params': {
            'kernel': 1.0 * Matern(length_scale=1.0, nu=1.5),
            'alpha': 1e-10,
            'normalize_y': True,
            'random_state': 42,
        },
        'name': 'GP_ITRf_Matern'
    })

    candidates.append({
        'model': GaussianProcessRegressor,
        'params': {
            'kernel': 1.0 * RBF(length_scale=1.0) + 1.0 * RationalQuadratic(),
            'alpha': 1e-10,
            'normalize_y': True,
            'random_state': 42,
        },
        'name': 'GP_ITRf_Composite'
    })

    # SVR（稳健的小样本选择）
    candidates.append({
        'model': SVR,
        'params': {
            'kernel': 'rbf',
            'C': 10000,
            'gamma': 1.0,
            'epsilon': 1e-10,
        },
        'name': 'SVR_ITRf'
    })

    # MLP（小网络，避免过拟合）
    candidates.append({
        'model': MLPRegressor,
        'params': {
            'hidden_layer_sizes': (32, 16),  # 更小的网络
            'activation': 'relu',
            'solver': 'adam',
            'alpha': 0.1,  # 更强的正则化
            'batch_size': 4,  # 小批量
            'learning_rate': 'adaptive',
            'learning_rate_init': 0.01,
            'max_iter': 2000,
            'early_stopping': True,
            'validation_fraction': 0.25,
            'n_iter_no_change': 100,
            'random_state': 42,
        },
        'name': 'MLP_Small_ITRf'
    })

    return candidates


# =============================================================================
# 改进的模型注册表
# =============================================================================

ENHANCED_MODEL_REGISTRY = {
    'deltaH': {
        'candidates': get_deltaH_candidates(),
        'use_ensemble': True,
        'primary_model': XGBRegressor if HAS_XGBOOST else RandomForestRegressor,
        'primary_params': XGBOOST_CONFIGS['high_performance'] if HAS_XGBOOST else RF_CONFIGS['high_performance'],
    },
    'EC': {
        'candidates': get_EC_candidates(),
        'use_ensemble': False,  # Disabled ensemble - single model works better for EC
        'primary_model': RandomForestRegressor,
        'primary_params': {
            'n_estimators': 500,
            'max_depth': 20,
            'min_samples_split': 2,
            'min_samples_leaf': 1,
            'max_features': 0.7,
            'random_state': 42,
            'n_jobs': 1,
        },
    },
    'TC': {
        'candidates': get_TC_candidates(),
        'use_ensemble': True,
        'primary_model': SVR,
        'primary_params': {
            'kernel': 'rbf',
            'C': 10000,
            'gamma': 0.001,
            'epsilon': 0.0001,
        },
    },
    'ITRm': {
        'candidates': get_ITRm_candidates(),
        'use_ensemble': False,  # 小样本禁用集成
        'primary_model': GaussianProcessRegressor,
        'primary_params': {
            'kernel': 1.0 * Matern(length_scale=1.0, nu=1.5),
        'alpha': 1e-9,  # Increased for better numerical stability
            'normalize_y': True,
            'random_state': 42,
        },
    },
    'ITRf': {
        'candidates': get_ITRf_candidates(),
        'use_ensemble': False,  # 小样本禁用集成
        'primary_model': GaussianProcessRegressor,
        'primary_params': {
            'kernel': 1.0 * Matern(length_scale=1.0, nu=1.5),
            'alpha': 1e-9,  # Increased for better numerical stability
            'normalize_y': True,
            'random_state': 42,
        },
    },
}


# =============================================================================
# 高级模型训练器
# =============================================================================

class EnhancedModelTrainer:
    """高级模型训练器，支持集成学习和自动模型选择"""

    def __init__(self, model_name, config, use_log_transform=False):
        """
        Args:
            model_name: 模型名称
            config: 模型配置
            use_log_transform: 是否使用log变换
        """
        self.model_name = model_name
        self.config = config
        self.use_log_transform = use_log_transform
        self.model = None
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.feature_names = None
        self.best_candidate_name = None
        self.cv_scores = []

    def _select_best_with_cv(self, X, y, candidates, cv_folds=5, use_loocv=False):
        """使用交叉验证选择最佳模型"""
        from sklearn.metrics import mean_squared_error, make_scorer
        from sklearn.model_selection import LeaveOneOut

        X_scaled = self.scaler_X.fit_transform(X)

        y_work = y.copy()
        if self.use_log_transform:
            y_work = np.log10(np.clip(y_work, 1e-30, None))

        y_scaled = self.scaler_y.fit_transform(y_work.reshape(-1, 1)).ravel()

        best_score = float('inf')
        best_candidate = None
        all_scores = []

        if use_loocv:
            kf = LeaveOneOut()
        else:
            kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

        for cand in candidates:
            model_class = cand['model']
            params = cand['params'].copy()

            try:
                scores = cross_val_score(
                    model_class(**params),
                    X_scaled,
                    y_scaled,
                    cv=kf,
                    scoring='neg_root_mean_squared_error',
                    n_jobs=1  # Windows兼容性
                )

                mean_score = -np.mean(scores)
                std_score = np.std(scores)

                all_scores.append({
                    'name': cand['name'],
                    'mean_rmse': mean_score,
                    'std_rmse': std_score,
                    'scores': list(scores)
                })

                if mean_score < best_score:
                    best_score = mean_score
                    best_candidate = cand

                print(f"    {cand['name']:20s}: RMSE = {mean_score:.6f} ± {std_score:.6f}")

            except Exception as e:
                print(f"    {cand['name']:20s}: Error - {str(e)[:50]}")
                continue

        self.cv_scores = all_scores

        return best_candidate

    def _create_ensemble(self, X, y, candidates, top_n=3):
        """创建集成模型（使用top_n个最佳模型）"""
        X_scaled = self.scaler_X.fit_transform(X)

        y_work = y.copy()
        if self.use_log_transform:
            y_work = np.log10(np.clip(y_work, 1e-30, None))

        y_scaled = self.scaler_y.fit_transform(y_work.reshape(-1, 1)).ravel()

        # 评估所有候选
        scored_candidates = []

        for cand in candidates:
            model_class = cand['model']
            params = cand['params'].copy()

            try:
                scores = cross_val_score(
                    model_class(**params),
                    X_scaled,
                    y_scaled,
                    cv=5,
                    scoring='neg_root_mean_squared_error',
                    n_jobs=1  # Windows兼容性
                )

                mean_score = -np.mean(scores)
                scored_candidates.append((mean_score, cand))

            except:
                continue

        # 按分数排序
        scored_candidates.sort(key=lambda x: x[0])

        # 选择top_n个最佳模型
        top_candidates = scored_candidates[:top_n]
        base_models = []

        print(f"  Ensemble members (top {top_n}):")
        for score, cand in top_candidates:
            print(f"    {cand['name']:20s}: RMSE = {score:.6f}")
            base_models.append(cand['model'](**cand['params']))

        # best_candidate = scored_candidates[0][1]
        # self.best_candidate_name = f"Ensemble({best_candidate['name']})"

        return create_stacking_model(base_models)

    def fit(self, X, y, feature_names=None, use_ensemble=True, use_loocv=False):
        """
        训练模型

        Args:
            X: 输入特征
            y: 目标值
            feature_names: 特征名称
            use_ensemble: 是否使用集成学习
            use_loocv: 是否使用LOOCV进行模型选择（小样本时使用）
        """
        self.feature_names = feature_names
        candidates = self.config.get('candidates', [])

        if not candidates:
            # 使用默认模型
            model_config = {
                'model': self.config['primary_model'],
                'params': self.config['primary_params'],
                'name': 'Primary'
            }
            candidates = [model_config]

        print(f"\nTraining {self.model_name}:")

        # 标准化输入
        X_scaled = self.scaler_X.fit_transform(X)

        # Log变换
        y_work = y.copy()
        if self.use_log_transform:
            y_work = np.log10(np.clip(y_work, 1e-30, None))

        # 标准化输出
        y_scaled = self.scaler_y.fit_transform(y_work.reshape(-1, 1)).ravel()

        # 选择模型
        if use_ensemble and len(candidates) >= 3:
            # 使用集成
            print(f"  Using ensemble stacking (from {len(candidates)} candidates)")
            self.model = self._create_ensemble(X, y, candidates, top_n=3)
            self.best_candidate_name = 'StackingEnsemble'
        else:
            # 选择最佳单一模型
            cv_label = "LOOCV" if use_loocv else "CV"
            print(f"  Selecting best model from {len(candidates)} candidates ({cv_label}):")
            best_candidate = self._select_best_with_cv(X, y, candidates, use_loocv=use_loocv)
            self.model = best_candidate['model'](**best_candidate['params'])
            self.best_candidate_name = best_candidate['name']

        print(f"  Selected: {self.best_candidate_name}")

        # 训练最终模型
        self.model.fit(X_scaled, y_scaled)

    def predict(self, X):
        """预测"""
        X_scaled = self.scaler_X.transform(X)
        y_pred_scaled = self.model.predict(X_scaled)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

        if self.use_log_transform:
            y_pred = 10 ** y_pred

        return y_pred

    def evaluate(self, X, y, save_csv_path=None):
        """评估模型

        Args:
            X: 测试集特征
            y: 测试集目标值
            save_csv_path: 如果提供，将预测结果保存为CSV文件
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        import pandas as pd

        y_pred = self.predict(X)

        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)

        # 保存预测结果到CSV（如果指定了路径）
        if save_csv_path is not None:
            df = pd.DataFrame({
                'actual': y,
                'predicted': y_pred
            })
            df.to_csv(save_csv_path, index=False)
            print(f"  Saved predictions to: {save_csv_path}")

        return {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }

    def evaluate_loocv(self, X, y, save_csv_path=None):
        """Leave-One-Out CV evaluation for small-sample modules

        Args:
            X: 测试集特征
            y: 测试集目标值
            save_csv_path: 如果提供，将预测结果保存为CSV文件
        """
        from sklearn.model_selection import LeaveOneOut, cross_val_predict
        from sklearn.base import clone
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        import pandas as pd

        X_scaled = self.scaler_X.transform(X)

        y_work = y.copy()
        if self.use_log_transform:
            y_work = np.log10(np.clip(y_work, 1e-30, None))
        y_scaled = self.scaler_y.transform(y_work.reshape(-1, 1)).ravel()

        loocv = LeaveOneOut()
        y_pred_scaled = cross_val_predict(clone(self.model), X_scaled, y_scaled, cv=loocv)

        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        if self.use_log_transform:
            y_pred = 10 ** y_pred

        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)
        r2 = r2_score(y, y_pred)

        # 保存预测结果到CSV（如果指定了路径）
        if save_csv_path is not None:
            df = pd.DataFrame({
                'actual': y,
                'predicted': y_pred
            })
            df.to_csv(save_csv_path, index=False)
            print(f"  Saved LOOCV predictions to: {save_csv_path}")

        return {'rmse': rmse, 'mae': mae, 'r2': r2}

    def save(self, output_dir):
        """保存模型"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        joblib.dump({
            'model': self.model,
            'scaler_X': self.scaler_X,
            'scaler_y': self.scaler_y,
            'model_name': self.model_name,
            'use_log_transform': self.use_log_transform,
            'best_candidate_name': self.best_candidate_name,
            'cv_scores': self.cv_scores,
        }, output_path / 'model.joblib')

    @classmethod
    def load(cls, input_dir):
        """加载模型"""
        input_path = Path(input_dir)
        data = joblib.load(input_path / 'model.joblib')

        # 创建虚拟配置
        config = {
            'primary_model': type(data['model']),
            'primary_params': {},
        }

        trainer = cls(data['model_name'], config, data['use_log_transform'])
        trainer.model = data['model']
        trainer.scaler_X = data['scaler_X']
        trainer.scaler_y = data['scaler_y']
        trainer.best_candidate_name = data.get('best_candidate_name', 'Unknown')
        trainer.cv_scores = data.get('cv_scores', [])

        return trainer


if __name__ == "__main__":
    print("Enhanced Model Configuration")
    print("=" * 60)

    for model_name, config in ENHANCED_MODEL_REGISTRY.items():
        print(f"\n{model_name}:")
        print(f"  Candidates: {len(config['candidates'])}")
        print(f"  Use Ensemble: {config['use_ensemble']}")
        print(f"  Primary: {config['primary_model'].__name__}")
