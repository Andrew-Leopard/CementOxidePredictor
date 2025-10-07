def main():
    # File path - please modify to your actual file path
    file_path = "Qufu_Training_Test_Data.xlsx"
    
    # Create predictor instance
    predictor = CementOxidePredictor()
    
    # Run complete analysis
    results = predictor.run_complete_analysis(file_path)
    
    return predictor, results

# If running this file directly
if __name__ == "__main__":
    predictor, results = main()
    
    # Save models (optional)
    # for oxide_name, model in predictor.models.items():
    #     model.save_model(f'tabnet_{oxide_name}_model')