# user_profile.py

import pandas as pd 

def _calculate_bmi_category(bmi):
    """Assigns a category based on standard BMI ranges."""
    if bmi < 18.5:
        return 'Underweight'
    elif 18.5 <= bmi < 25:
        return 'Healthy Weight'
    elif 25 <= bmi < 30:
        return 'Overweight'
    else:
        return 'Obese'

def get_profile_from_metrics(actual_weight, dream_weight, heart_rate, bmi):
    """
    Calculates user health profile and determines the primary dietary recommendations 
    based on direct input metrics.
    
    Args:
        actual_weight (float): The user's current weight.
        dream_weight (float): The user's target weight.
        heart_rate (int): The user's resting or average heart rate.
        bmi (float): The user's calculated BMI.
        
    Returns:
        dict: Profile including goal and a list of required diet tags.
    """
    
    bmi_category = _calculate_bmi_category(bmi)
    weight_diff = actual_weight - dream_weight
    
    required_diets = set()
    
    if bmi_category == 'Obese' or (bmi_category == 'Overweight' and weight_diff > 0):
        required_diets.update(['low_fat_diet', 'high_fiber_diet', 'low_carb_diet'])
        goal = 'Weight Loss'
    elif bmi_category == 'Underweight' and weight_diff < 0:
        required_diets.update(['high_protien_diet', 'high_fiber_diet'])
        goal = 'Weight Gain'
    else:
        required_diets.update(['dash_diet', 'alkaline_diet'])
        goal = 'Maintenance'
        
    if heart_rate > 150:
        required_diets.add('low_sodium_diet')

    profile = {
        'goal': goal,
        'bmi_category': bmi_category, # Added for more context in UI
        'required_diets': list(required_diets)
    }
    
    return profile