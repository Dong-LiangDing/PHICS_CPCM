"""
改进的多尺度因果建模框架
使用增强的模型配置来提升预测精度
"""

import numpy as np
import pandas as pd
from pathlib import Path
import joblib
import json
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# 导入增强的模型配置
from enhanced_model_config import ENHANCED_MODEL_REGISTRY, EnhancedModelTrainer


# =============================================================================
# 因果图定义
# =============================================================================
CAUSAL_GRAPH = {
    'deltaH': {
        'inputs': ['n', 'Vf'],
        'outputs': ['deltaH'],
        'data_sheet': 'CnH(2n+2)-Vf-deltaH',
        'use_log_transform': False
    },
    'EC': {
        'inputs': ['Vf', 'ER'],
        'outputs': ['EC'],
        'data_sheet': 'Vf-ER-EC',
        'use_log_transform': True  # 目标值使用log10提升稳定性，ER已在load_data_from_excel中log10变换
    },
    'ITRm': {
        'inputs': ['t', 'Phase'],
        'outputs': ['ITRm'],
        'data_sheet': 't-Phase-ITRm',
        'use_log_transform': False  # ITRm在load_data_from_excel中已进行log10变换
    },
    'ITRf': {
        'inputs': ['t', 'Phase'],
        'outputs': ['ITRf'],
        'data_sheet': 't-Phase-ITRf',
        'use_log_transform': False  # ITRf在load_data_from_excel中已进行log10变换
    },
    'TC': {
        'inputs': ['Vf', 'ITRm', 'ITRf'],
        'outputs': ['TC'],
        'data_sheet': 'Vf-ITRm-ITRf-TC',
        'cascade_from': ['ITRm', 'ITRf'],
        'use_log_transform': False
    }
}

# Phase编码顺序
PHASE_ORDER = ['am', 'gamma', 'theta', 'alpha']
PHASE_ONEHOT = {phase: i for i, phase in enumerate(PHASE_ORDER)}


def encode_phase_onehot(phase):
    """将Phase编码为one-hot向量"""
    phase_onehot = np.zeros(len(PHASE_ORDER))
    phase_lower = str(phase).strip().lower()
    if phase_lower in PHASE_ORDER:
        phase_onehot[PHASE_ORDER.index(phase_lower)] = 1.0
    return phase_onehot



# =============================================================================
# 改进的多尺度因果模型类
# =============================================================================
class EnhancedCausalMultiscaleModel:
    """改进的多尺度因果模型"""

    def __init__(self, use_ensemble=True):
        """
        初始化模型

        Args:
            use_ensemble: 是否使用集成学习
        """
        self.modules = {}
        self.metrics = {}
        self.scalers = {}
        self.causal_graph = CAUSAL_GRAPH
        self.use_ensemble = use_ensemble
        self.data_loaded = False

    def load_data_from_excel(self, excel_path):
        """从Excel文件加载数据"""
        excel_path = Path(excel_path)
        if not excel_path.exists():
            raise FileNotFoundError(f"Excel file not found: {excel_path}")

        data_dict = {}
        df_dict = pd.read_excel(excel_path, sheet_name=None)

        print(f"  Found {len(df_dict)} sheets in Excel file")

        for module_name, config in self.causal_graph.items():
            sheet_name = config['data_sheet']
            if sheet_name not in df_dict:
                print(f"  Warning: Sheet '{sheet_name}' not found for module {module_name}")
                continue

            df = df_dict[sheet_name].copy()

            # 处理列名编码问题
            y_feature = config['outputs'][0]

            # 找到实际的列名
            actual_y_feature = None
            for col in df.columns:
                if y_feature in str(col):
                    actual_y_feature = col
                    break

            if actual_y_feature is None:
                print(f"  Warning: Output feature '{y_feature}' not found in sheet '{sheet_name}'")
                print(f"  Available columns: {list(df.columns)}")
                continue

            # 对ER和ITRm/ITRf进行log10变换
            for feat in ['ER', 'ITRm', 'ITRf']:
                if feat in df.columns:
                    df[feat] = np.log10(df[feat].replace(0, np.nan).fillna(1e-30).clip(lower=1e-30))

            # 处理Phase编码
            if 'Phase' in df.columns:
                phase_onehot = np.zeros((len(df), len(PHASE_ORDER)))
                for i, ph in enumerate(df["Phase"].astype(str).str.strip().str.lower()):
                    if ph in PHASE_ORDER:
                        phase_onehot[i, PHASE_ORDER.index(ph)] = 1.0

                # 将one-hot编码添加到DataFrame
                for j, phase in enumerate(PHASE_ORDER):
                    df[f'Phase_{phase}'] = phase_onehot[:, j]

            # 处理输入特征名
            X_features = config['inputs'].copy()
            if 'Phase' in X_features:
                X_features.remove('Phase')
                X_features += [f'Phase_{p}' for p in PHASE_ORDER]

            # 准备输入
            X = df[X_features].values

            # 准备输出
            y = df[actual_y_feature].values

            data_dict[module_name] = {
                'X': X,
                'y': y,
                'feature_names': X_features,
                'y_feature': actual_y_feature
            }
            print(f"  Loaded {module_name}: {len(X)} samples, "
                  f"inputs: {X_features}, output: {actual_y_feature}")

        self.data_loaded = len(data_dict) > 0
        return data_dict

    def train(self, data_dict, test_size=0.2, seed=42, save_pred_csv=False, output_dir=None):
        """
        训练所有模块

        Args:
            data_dict: 数据字典
            test_size: 测试集比例
            seed: 随机种子
            save_pred_csv: 是否保存预测结果到CSV文件
            output_dir: CSV文件保存目录（如果save_pred_csv=True）
        """
        print("\n" + "="*70)
        print("Training with Enhanced Model Configuration")
        print("="*70)

        for module_name, config in self.causal_graph.items():
            if module_name not in data_dict:
                print(f"  Skipping {module_name} (no data)")
                continue

            data = data_dict[module_name]
            X, y = data['X'], data['y']

            # Small-sample modules (<=30 samples): use all data + LOOCV evaluation
            small_sample = len(X) <= 30
            if small_sample:
                X_train, y_train = X, y
                use_loocv = True
            else:
                # 划分训练集和测试集
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=seed
                )
                use_loocv = False

            # 创建模型训练器
            model_config = ENHANCED_MODEL_REGISTRY.get(module_name, {
                'primary_model': None,
                'primary_params': {},
                'candidates': []
            })

            trainer = EnhancedModelTrainer(
                model_name=module_name,
                config=model_config,
                use_log_transform=config['use_log_transform']
            )

            # 训练 - 使用模块特定的ensemble设置
            module_use_ensemble = model_config.get('use_ensemble', self.use_ensemble)
            trainer.fit(X_train, y_train, feature_names=data.get('feature_names'),
                        use_ensemble=module_use_ensemble, use_loocv=use_loocv)

            # 评估
            csv_path = None
            if save_pred_csv and output_dir is not None:
                csv_path = Path(output_dir) / f"{module_name}_pred_vs_actual.csv"

            if small_sample:
                metrics = trainer.evaluate_loocv(X_train, y_train, save_csv_path=csv_path)
                n_test_reported = len(X_train)  # LOOCV evaluates all n samples
            else:
                if save_pred_csv:
                    metrics = trainer.evaluate(X_test, y_test, save_csv_path=csv_path)
                else:
                    metrics = trainer.evaluate(X_test, y_test)
                n_test_reported = len(X_test)

            # 保存
            self.modules[module_name] = trainer
            self.metrics[module_name] = {
                'test': metrics,
                'train_samples': len(X_train),
                'test_samples': n_test_reported,
                'selected_model': trainer.best_candidate_name
            }

            # 打印结果
            print(f"\n{'─'*70}")
            print(f"Test Results for {module_name}:")
            print(f"  Selected Model: {trainer.best_candidate_name}")
            if small_sample:
                print(f"  Train samples: {len(X_train)} (all), Evaluation: LOOCV")
            else:
                print(f"  Train samples: {len(X_train)}, Test samples: {len(X_test)}")
            print(f"  RMSE: {metrics['rmse']:.6f}")
            print(f"  MAE: {metrics['mae']:.6f}")
            print(f"  R2: {metrics['r2']:.4f}")

    def predict(self, module_name, X):
        """预测单个模块"""
        if module_name not in self.modules:
            raise ValueError(f"Module {module_name} not trained")

        return self.modules[module_name].predict(X)

    def predict_all(self, n=None, Vf=None, t=None, Phase=None, ER=None):
        """预测所有属性"""
        predictions = {}

        # deltaH: (n, Vf) -> deltaH
        if n is not None and Vf is not None and 'deltaH' in self.modules:
            X = np.array([[n, Vf]])
            predictions['deltaH'] = float(self.predict('deltaH', X))

        # EC: (Vf, ER) -> EC
        if Vf is not None and ER is not None and 'EC' in self.modules:
            X = np.array([[Vf, np.log10(ER)]])
            predictions['EC'] = float(self.predict('EC', X))

        # ITRm: (t, Phase) -> ITRm
        if t is not None and Phase is not None and 'ITRm' in self.modules:
            phase_onehot = encode_phase_onehot(Phase)
            X = np.array([[t] + list(phase_onehot)])
            predictions['ITRm'] = float(10 ** self.predict('ITRm', X))

        # ITRf: (t, Phase) -> ITRf
        if t is not None and Phase is not None and 'ITRf' in self.modules:
            phase_onehot = encode_phase_onehot(Phase)
            X = np.array([[t] + list(phase_onehot)])
            predictions['ITRf'] = float(10 ** self.predict('ITRf', X))

        # TC: (Vf, ITRm, ITRf) -> TC
        if Vf is not None and 'ITRm' in predictions and 'ITRf' in predictions and 'TC' in self.modules:
            X = np.array([[Vf,
                          np.log10(predictions['ITRm']),
                          np.log10(predictions['ITRf'])]])
            predictions['TC'] = float(self.predict('TC', X))

        return predictions

    def cascade_predict_TC(self, t, Phase, Vf):
        """级联预测TC"""
        phase_onehot = encode_phase_onehot(Phase)
        X_phase = np.array([[t] + list(phase_onehot)])

        ITRm_log = float(self.predict('ITRm', X_phase))
        ITRf_log = float(self.predict('ITRf', X_phase))
        ITRm = 10 ** ITRm_log
        ITRf = 10 ** ITRf_log

        X_tc = np.array([[Vf, ITRm_log, ITRf_log]])
        TC = float(self.predict('TC', X_tc))

        details = {
            'ITRm': ITRm,
            'ITRf': ITRf,
            'TC': TC
        }

        return TC, details

    def print_summary(self):
        """打印模型摘要"""
        print("\n" + "="*70)
        print("Enhanced Model Summary")
        print("="*70)

        for module_name, metrics in self.metrics.items():
            print(f"\n{module_name}:")
            test_metrics = metrics['test']
            print(f"  Selected Model: {metrics.get('selected_model', 'N/A')}")
            print(f"  Train samples: {metrics['train_samples']}")
            print(f"  Test samples: {metrics['test_samples']}")
            print(f"  RMSE: {test_metrics['rmse']:.6f}")
            print(f"  MAE: {test_metrics['mae']:.6f}")
            print(f"  R2: {test_metrics['r2']:.4f}")

    def save(self, output_dir):
        """保存模型"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for module_name, trainer in self.modules.items():
            module_dir = output_path / module_name
            trainer.save(module_dir)

        with open(output_path / 'metrics.json', 'w') as f:
            json.dump(self.metrics, f, indent=2)

        graph_serializable = {}
        for k, v in self.causal_graph.items():
            graph_serializable[k] = {
                'inputs': v['inputs'],
                'outputs': v['outputs'],
                'data_sheet': v['data_sheet'],
                'use_log_transform': v['use_log_transform']
            }
        with open(output_path / 'causal_graph.json', 'w') as f:
            json.dump(graph_serializable, f, indent=2)

        print(f"\n{'='*70}")
        print(f"Models saved to {output_path}")
        print(f"{'='*70}")

    @classmethod
    def load(cls, input_dir):
        """加载模型"""
        input_path = Path(input_dir)

        model = cls()

        for module_name in CAUSAL_GRAPH.keys():
            module_dir = input_path / module_name
            if module_dir.exists() and (module_dir / 'model.joblib').exists():
                model.modules[module_name] = EnhancedModelTrainer.load(module_dir)
            else:
                print(f"Warning: {module_name} model not found")

        metrics_file = input_path / 'metrics.json'
        if metrics_file.exists():
            with open(metrics_file, 'r') as f:
                model.metrics = json.load(f)

        model.data_loaded = len(model.modules) > 0

        return model


if __name__ == "__main__":
    print("Enhanced Causal Multiscale Model")
    print("="*60)

    model = EnhancedCausalMultiscaleModel(use_ensemble=True)

    print("\nCausal Graph:")
    for module_name, config in CAUSAL_GRAPH.items():
        print(f"\n{module_name}:")
        print(f"  Inputs: {config['inputs']}")
        print(f"  Outputs: {config['outputs']}")
        print(f"  Data sheet: {config['data_sheet']}")

    print("\n\nModel Registry:")
    for name, config in ENHANCED_MODEL_REGISTRY.items():
        print(f"\n{name}:")
        print(f"  Candidates: {len(config['candidates'])}")
        print(f"  Use Ensemble: {config['use_ensemble']}")
