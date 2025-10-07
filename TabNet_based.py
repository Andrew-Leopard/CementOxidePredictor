import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from pytorch_tabnet.tab_model import TabNetRegressor
import torch
import warnings
warnings.filterwarnings('ignore')

class CementOxidePredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.results = {}
        
    def load_data(self, file_path):
        print("loading...")
        df = pd.read_excel(file_path, sheet_name='Sheet1')
        data = df.iloc[1:].reset_index(drop=True)
        
        sample_ids = data.iloc[:, 0]  
        oxides = data.iloc[:, 1:5]   
        spectra = data.iloc[:, 5:]    
        
     
        oxides = oxides.apply(pd.to_numeric, errors='coerce').fillna(0)
        spectra = spectra.apply(pd.to_numeric, errors='coerce').fillna(0)
        
        print(f"finish: {spectra.shape[0]}, {spectra.shape[1]}")
        return sample_ids, oxides, spectra
    
    def preprocess_data(self, spectra, oxides, test_size=0.2, random_state=42):
        
        scaler = StandardScaler()
        spectra_scaled = scaler.fit_transform(spectra)
        
        X_train, X_test, y_train, y_test = train_test_split(
            spectra_scaled, oxides, test_size=test_size, random_state=random_state
        )
        
        X_train = np.array(X_train, dtype=np.float32)
        X_test = np.array(X_test, dtype=np.float32)
        y_train = np.array(y_train, dtype=np.float32)
        y_test = np.array(y_test, dtype=np.float32)
        
        return X_train, X_test, y_train, y_test, scaler
    
    def train_tabnet_models(self, X_train, X_test, y_train, y_test, oxide_names):
        
        for i, oxide_name in enumerate(oxide_names):

            y_train_oxide = y_train[:, i].reshape(-1, 1)
            y_test_oxide = y_test[:, i].reshape(-1, 1)
            
            # TabNet
            tabnet_model = TabNetRegressor(
                n_d=64,                    
                n_a=64,                    
                n_steps=5,                
                gamma=1.5,                 
                cat_idxs=[],              
                cat_dims=[],               
                cat_emb_dim=1,            
                n_independent=2,           
                n_shared=2,               
                momentum=0.02,             
                clip_value=2.0,            
                lambda_sparse=1e-4,        
                optimizer_fn=torch.optim.Adam,
                optimizer_params=dict(lr=2e-2),
                scheduler_fn=torch.optim.lr_scheduler.StepLR,
                scheduler_params={"step_size": 50, "gamma": 0.9},
                mask_type='entmax',       
                device_name='cuda' if torch.cuda.is_available() else 'cpu'
            )
            
            tabnet_model.fit(
                X_train=X_train,
                y_train=y_train_oxide,
                eval_set=[(X_test, y_test_oxide)],
                max_epochs=200,
                patience=30,
                batch_size=256,
                virtual_batch_size=32,
                num_workers=0,
                drop_last=False,
                eval_metric=['rmse']
            )
            
            y_pred = tabnet_model.predict(X_test)
            
            mse = mean_squared_error(y_test_oxide, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(y_test_oxide, y_pred)
            r2 = r2_score(y_test_oxide, y_pred)
            
            self.models[oxide_name] = tabnet_model
            self.results[oxide_name] = {
                'model': tabnet_model,
                'y_test': y_test_oxide,
                'y_pred': y_pred,
                'mse': mse,
                'rmse': rmse,
                'mae': mae,
                'r2': r2
            }
            
            print(f"{oxide_name} - RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
    
    def visualize_results(self):
        
        oxide_names = list(self.results.keys())
        n_oxides = len(oxide_names)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, oxide_name in enumerate(oxide_names):
            result = self.results[oxide_name]
            y_test = result['y_test'].flatten()
            y_pred = result['y_pred'].flatten()
            
            scatter = axes[i].scatter(y_test, y_pred, alpha=0.6, c=y_test, cmap='viridis')
            axes[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            axes[i].set_xlabel('act', fontsize=12)
            axes[i].set_ylabel('pre', fontsize=12)
            axes[i].set_title(f'{oxide_name} - TabNet (R² = {result["r2"]:.4f})', fontsize=14)
            axes[i].grid(True, alpha=0.3)
     
            plt.colorbar(scatter, ax=axes[i])
        
        plt.tight_layout()
        plt.show()
        
  
        self.plot_performance_comparison()
    
    def plot_performance_comparison(self):

        oxide_names = list(self.results.keys())
        r2_scores = [self.results[name]['r2'] for name in oxide_names]
        rmse_scores = [self.results[name]['rmse'] for name in oxide_names]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        bars1 = ax1.bar(oxide_names, r2_scores, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
        ax1.set_ylabel('R² Score', fontsize=12)
        ax1.set_title('TabNet R² score', fontsize=14)
        ax1.grid(True, alpha=0.3, axis='y')
        
        for bar, score in zip(bars1, r2_scores):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.4f}', ha='center', va='bottom', fontsize=10)
        
        bars2 = ax2.bar(oxide_names, rmse_scores, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])
        ax2.set_ylabel('RMSE', fontsize=12)
        ax2.set_title('TabNet RMSE score', fontsize=14)
        ax2.grid(True, alpha=0.3, axis='y')
  
        for bar, score in zip(bars2, rmse_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                    f'{score:.4f}', ha='center', va='bottom', fontsize=10)
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, spectra_columns):
        
        oxide_names = list(self.models.keys())
        
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        axes = axes.ravel()
        
        for i, oxide_name in enumerate(oxide_names):
            model = self.models[oxide_name]

            feature_importance = np.mean(np.abs(model.feature_importances_), axis=0)
            
            top_n = 20
            indices = np.argsort(feature_importance)[-top_n:]
            
            axes[i].barh(range(top_n), feature_importance[indices])
            axes[i].set_yticks(range(top_n))
 
            feature_names = [f"{float(spectra_columns[j]):.1f}nm" for j in indices]
            axes[i].set_yticklabels(feature_names)
            axes[i].set_xlabel('importance')
            axes[i].set_title(f'{oxide_name} - {top_n}')
        
        plt.tight_layout()
        plt.show()
    
    def predict_new_sample(self, new_spectra, scaler):

        new_spectra_scaled = scaler.transform(new_spectra.reshape(1, -1))
        new_spectra_scaled = np.array(new_spectra_scaled, dtype=np.float32)
        
        predictions = {}
        for oxide_name, model in self.models.items():
            prediction = model.predict(new_spectra_scaled)[0][0]
            predictions[oxide_name] = prediction
        
        return predictions
    
    def run_complete_analysis(self, file_path):

        sample_ids, oxides, spectra = self.load_data(file_path)
        oxide_names = ['Si', 'Al', 'Fe', 'Ca']
   
        X_train, X_test, y_train, y_test, scaler = self.preprocess_data(spectra, oxides)
        
        self.train_tabnet_models(X_train, X_test, y_train, y_test, oxide_names)
       
        self.visualize_results()

        self.plot_feature_importance(spectra.columns)
       
        self.print_summary()
        
        return self.results

    def print_summary(self):
        
        for oxide_name, result in self.results.items():
            print(f"\n{oxide_name}:")
            print(f"  R² Score: {result['r2']:.4f}")
            print(f"  RMSE: {result['rmse']:.4f}")
            print(f"  MAE: {result['mae']:.4f}")
            print(f"  MSE: {result['mse']:.4f}")

