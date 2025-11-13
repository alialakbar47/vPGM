#
# vpgm_system.py
#
# Implementation of the vPGM (Verbalized Probabilistic Graphical Modeling) framework
# Based on the paper "Verbalized Probabilistic Graphical Modeling" (arXiv:2406.05516v3)
#

import os
import re
import numpy as np
from scipy.optimize import minimize

# Import LLM providers
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


class VPGM_System:
    """
    A class to implement the vPGM framework.
    It orchestrates LLM calls to discover a PGM structure and perform inference.
    
    The system operates in three main stages:
    1. Graphical Structure Discovery: Uses a powerful LLM to define latent variables and dependencies
    2. Prompting-Based Inference: Constructs inference prompts and performs probabilistic reasoning
    3. Prediction Under Uncertainty: Samples multiple inference runs and averages results
    
    Additionally supports BayesVPGM extension for calibrated predictions.
    """
    
    def __init__(self, discovery_model="gpt-4-turbo", inference_model="gpt-3.5-turbo-1106", 
                 temperature=0.2, provider="auto"):
        """
        Initialize the vPGM system.
        
        Args:
            discovery_model (str): Model to use for structure discovery 
                                  (default: gpt-4-turbo for OpenAI, gemini-1.5-pro for Gemini)
            inference_model (str): Model to use for inference 
                                  (default: gpt-3.5-turbo-1106 for OpenAI, gemini-1.5-flash for Gemini)
            temperature (float): Temperature parameter for LLM calls (default: 0.2)
            provider (str): LLM provider - "openai", "gemini", or "auto" (default: auto)
        """
        self.temperature = temperature
        self.provider = self._detect_provider(provider, discovery_model)
        
        # Initialize the appropriate client
        if self.provider == "openai":
            if not OPENAI_AVAILABLE:
                raise ImportError("OpenAI library not installed. Run: pip install openai")
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable not set")
            self.client = OpenAI(api_key=api_key)
            
        elif self.provider == "gemini":
            if not GEMINI_AVAILABLE:
                raise ImportError("Google Generative AI library not installed. Run: pip install google-generativeai")
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GEMINI_API_KEY or GOOGLE_API_KEY environment variable not set")
            genai.configure(api_key=api_key)
            self.client = genai
        
        # Set default models based on provider
        if self.provider == "gemini" and discovery_model == "gpt-4-turbo":
            self.discovery_model = "gemini-1.5-pro"
        else:
            self.discovery_model = discovery_model
            
        if self.provider == "gemini" and inference_model == "gpt-3.5-turbo-1106":
            self.inference_model = "gemini-1.5-flash"
        else:
            self.inference_model = inference_model
        
        self.verbalized_structure = None  # To store the discovered PGM structure
        self.trained_lambda = None  # For the BayesVPGM extension
    
    def _detect_provider(self, provider, model_name):
        """
        Detect which LLM provider to use.
        
        Args:
            provider (str): User-specified provider or "auto"
            model_name (str): Model name to help with auto-detection
            
        Returns:
            str: "openai" or "gemini"
        """
        if provider.lower() == "auto":
            # Auto-detect based on model name
            if "gemini" in model_name.lower():
                return "gemini"
            elif "gpt" in model_name.lower() or "o1" in model_name.lower():
                return "openai"
            # Check which API key is available
            elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                return "gemini"
            elif os.environ.get("OPENAI_API_KEY"):
                return "openai"
            else:
                raise ValueError("No API key found. Set OPENAI_API_KEY or GEMINI_API_KEY")
        elif provider.lower() in ["openai", "gpt"]:
            return "openai"
        elif provider.lower() in ["gemini", "google"]:
            return "gemini"
        else:
            raise ValueError(f"Unknown provider: {provider}. Use 'openai', 'gemini', or 'auto'")

    def _call_llm(self, prompt, model, max_retries=3):
        """
        A wrapper for making LLM API calls with retry logic.
        Supports both OpenAI and Google Gemini APIs.
        
        Args:
            prompt (str): The prompt to send to the LLM
            model (str): The model to use for the API call
            max_retries (int): Maximum number of retry attempts (default: 3)
            
        Returns:
            str: The LLM's response text
            
        Raises:
            Exception: If all retry attempts fail
        """
        for attempt in range(max_retries):
            try:
                if self.provider == "openai":
                    response = self.client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=self.temperature,
                    )
                    return response.choices[0].message.content
                    
                elif self.provider == "gemini":
                    # For Gemini API
                    gemini_model = self.client.GenerativeModel(model)
                    generation_config = {
                        "temperature": self.temperature,
                        "top_p": 0.95,
                        "max_output_tokens": 8192,
                    }
                    response = gemini_model.generate_content(
                        prompt,
                        generation_config=generation_config
                    )
                    return response.text
                    
            except Exception as e:
                print(f"API call failed on attempt {attempt + 1}: {e}")
                if attempt + 1 == max_retries:
                    raise
        return None

    def discover_structure(self, task_description, context, input_output_pairs, constraints):
        """
        Uses a powerful LLM to discover the latent variables and their dependencies.
        This corresponds to the "Graphical Structure Discovery" stage.
        
        Args:
            task_description (str): Description of the task to be performed
            context (str): Contextual information about the domain
            input_output_pairs (str): Examples of input-output data pairs
            constraints (str): Prior knowledge and constraints for the model
            
        Returns:
            str: The discovered PGM structure in natural language
        """
        prompt_template = f"""
Develop a Bayesian inference framework, denoted as P(Y|Z), to achieve the task: {task_description}. This entails identifying and defining a set of latent variables, Z = {{Z1, Z2,..., Zn}}, with n ≤ 4. These variables should capture the decision-making process of an expert evaluating an answer option.

Task Description: {task_description}

Context: {context}

Input-Output Data Pairs: {input_output_pairs}

Prior Knowledge and Constraints: {constraints}

First, define the latent variables. Then, define the dependencies between the variables (e.g., X -> Z1, Z1 -> Z3) where X is the observed input.
"""
        
        print("--- Discovering PGM Structure ---")
        self.verbalized_structure = self._call_llm(prompt_template, self.discovery_model)
        print("--- Structure Discovered ---")
        print(self.verbalized_structure)
        return self.verbalized_structure

    def _construct_inference_prompt(self, question, options, context_data):
        """
        Constructs the inference prompt using the discovered structure.
        
        Args:
            question (str): The question to answer
            options (list): List of possible answer options
            context_data (str): Additional context data for the question
            
        Returns:
            str: The formatted inference prompt
            
        Raises:
            ValueError: If structure has not been discovered yet
        """
        if not self.verbalized_structure:
            raise ValueError("Structure has not been discovered yet. Run discover_structure() first.")
        
        # Format options for display
        options_str = "\n".join([f"{i+1}. {opt}" for i, opt in enumerate(options)])
        
        prompt = f"""
You are a probabilistic reasoning agent. Your task is to evaluate the probability of each answer option being correct using Bayesian inference.

Question: {question}

Options:
{options_str}

Context Data: {context_data}

You must perform step-by-step probabilistic reasoning based on the following discovered framework:
--- FRAMEWORK START ---
{self.verbalized_structure}
--- FRAMEWORK END ---

Based on the framework, perform step-by-step reasoning for each latent variable. For each step, provide a verbal explanation and a numerical probability.

Finally, conclude with the probability distribution over the answer options. Format the final output clearly, like this:
P(Y=Option A) = 0.XXX
P(Y=Option B) = 0.XXX
P(Y=Option C) = 0.XXX

Replace "Option A", "Option B", etc. with the actual option text.
"""
        return prompt

    def _parse_probabilities(self, llm_output_text, options):
        """
        Parses the final probabilities from the LLM's text output.
        
        Args:
            llm_output_text (str): The LLM's output containing probability statements
            options (list): List of possible answer options
            
        Returns:
            dict: Dictionary mapping each option to its probability
        """
        prob_dict = {option: 0.0 for option in options}
        
        # Regex to find patterns like "P(Y=Option A) = 0.123" or similar variations
        for option in options:
            # Try multiple regex patterns to be robust to LLM output variations
            patterns = [
                # Standard format: P(Y=Option) = 0.123
                re.compile(f"P\\(Y\\s*=\\s*{re.escape(option)}\\)\\s*=\\s*([0-9]*\\.?[0-9]+)", re.IGNORECASE),
                # Alternative: P(Option) = 0.123
                re.compile(f"P\\({re.escape(option)}\\)\\s*=\\s*([0-9]*\\.?[0-9]+)", re.IGNORECASE),
                # With quotes: P(Y="Option") = 0.123
                re.compile(f"P\\(Y\\s*=\\s*['\"]?{re.escape(option)}['\"]?\\)\\s*=\\s*([0-9]*\\.?[0-9]+)", re.IGNORECASE),
            ]
            
            for pattern in patterns:
                match = pattern.search(llm_output_text)
                if match:
                    prob_dict[option] = float(match.group(1))
                    break
        
        # Normalize if probabilities don't sum to 1, as LLMs can make mistakes
        total_prob = sum(prob_dict.values())
        if total_prob > 0:
            for option in prob_dict:
                prob_dict[option] /= total_prob
        else:
            # If no probabilities were parsed, use uniform distribution
            uniform_prob = 1.0 / len(options)
            for option in prob_dict:
                prob_dict[option] = uniform_prob
        
        return prob_dict

    def predict(self, question, options, context_data, num_samples=3):
        """
        Performs the full vPGM prediction by sampling multiple responses and averaging.
        This implements the "Prediction Under Uncertainty" stage.
        
        Args:
            question (str): The question to answer
            options (list): List of possible answer options
            context_data (str): Additional context data for the question
            num_samples (int): Number of inference samples to run (default: 3)
            
        Returns:
            tuple: (final_prob_dist, categorical_predictions)
                - final_prob_dist: Dictionary mapping options to averaged probabilities
                - categorical_predictions: List of categorical predictions from each sample
        """
        inference_prompt = self._construct_inference_prompt(question, options, context_data)
        
        all_sample_probs = []
        categorical_predictions = []

        for i in range(num_samples):
            print(f"--- Running Inference Sample {i+1}/{num_samples} ---")
            llm_response = self._call_llm(inference_prompt, self.inference_model)
            
            # Parse probabilities and the categorical choice
            parsed_probs = self._parse_probabilities(llm_response, options)
            all_sample_probs.append(list(parsed_probs.values()))
            
            # Determine the categorical prediction for this sample
            if parsed_probs:
                best_option = max(parsed_probs, key=parsed_probs.get)
                categorical_predictions.append(options.index(best_option))
        
        # Average the probabilities across all samples
        if not all_sample_probs:
            return {opt: 1/len(options) for opt in options}, []

        avg_probs = np.mean(np.array(all_sample_probs), axis=0)
        final_prob_dist = {option: prob for option, prob in zip(options, avg_probs)}
        
        return final_prob_dist, categorical_predictions

    def train_bayes_vpgm(self, dev_data, beta=1.0):
        """
        Trains the BayesVPGM hyperparameter lambda on a development set.
        This implements the BayesVPGM extension for calibrated predictions.
        
        Args:
            dev_data (list): List of tuples, where each tuple is 
                           (initial_probs, sample_counts, true_label_index)
                - initial_probs: Initial probability distribution from vPGM predict()
                - sample_counts: List of counts for each category from samples
                - true_label_index: Index of the true label
            beta (float): Weight for calibration loss (default: 1.0)
            
        Returns:
            float: The optimal lambda value
        """
        def objective_function(lmbda, data):
            """
            Objective function combining cross-entropy loss and calibration loss.
            """
            lmbda_val = lmbda[0]
            if lmbda_val <= 0:
                return np.inf  # Constraint: lambda > 0
            
            all_posterior_probs = []
            all_true_labels = []

            for initial_probs, sample_counts, true_label_index in data:
                # Calculate posterior mean π_k^(mean)
                alpha = lmbda_val * np.array(initial_probs)
                n = np.array(sample_counts)
                posterior_mean = (n + alpha) / np.sum(n + alpha)
                all_posterior_probs.append(posterior_mean)
                
                # Create one-hot encoded true label
                one_hot_label = np.zeros_like(posterior_mean)
                one_hot_label[true_label_index] = 1
                all_true_labels.append(one_hot_label)

            # Calculate Losses
            all_posterior_probs = np.array(all_posterior_probs)
            all_true_labels = np.array(all_true_labels)
            
            # 1. Cross-Entropy Loss (L_ce)
            epsilon = 1e-12
            log_probs = np.log(all_posterior_probs + epsilon)
            loss_ce = -np.mean(np.sum(all_true_labels * log_probs, axis=1))

            # 2. Calibration Loss (L_cal)
            avg_predicted_prob_per_class = np.mean(all_posterior_probs, axis=0)
            empirical_fraction_per_class = np.mean(all_true_labels, axis=0)
            loss_cal = np.mean(np.abs(avg_predicted_prob_per_class - empirical_fraction_per_class))
            
            return loss_ce + beta * loss_cal

        # Initial guess for lambda
        initial_lambda = [1.0]
        
        print("--- Training BayesVPGM ---")
        print(f"Development set size: {len(dev_data)}")
        print(f"Beta (calibration weight): {beta}")
        
        # Run optimization
        result = minimize(
            objective_function, 
            initial_lambda, 
            args=(dev_data,), 
            method='L-BFGS-B', 
            bounds=[(1e-9, None)]
        )
        
        self.trained_lambda = result.x[0]
        print(f"--- BayesVPGM training complete. Optimal lambda = {self.trained_lambda:.6f} ---")
        print(f"Final loss: {result.fun:.6f}")
        
        return self.trained_lambda

    def predict_bayes_vpgm(self, question, options, context_data, num_samples=3):
        """
        Makes a calibrated prediction using the trained lambda.
        This uses the BayesVPGM extension for improved calibration.
        
        Args:
            question (str): The question to answer
            options (list): List of possible answer options
            context_data (str): Additional context data for the question
            num_samples (int): Number of inference samples to run (default: 3)
            
        Returns:
            dict: Dictionary mapping options to calibrated probabilities
            
        Raises:
            ValueError: If BayesVPGM has not been trained yet
        """
        if self.trained_lambda is None:
            raise ValueError("BayesVPGM not trained. Run train_bayes_vpgm() first.")

        # 1. Get initial beliefs from standard vPGM
        initial_prob_dist, categorical_predictions = self.predict(
            question, options, context_data, num_samples
        )
        
        # 2. Get sample counts (n_k)
        sample_counts = np.bincount(categorical_predictions, minlength=len(options))
        
        # 3. Get initial probabilities (p_k)
        initial_probs = np.array(list(initial_prob_dist.values()))

        # 4. Calculate alpha_k = lambda * p_k
        alpha = self.trained_lambda * initial_probs
        
        # 5. Calculate posterior mean
        posterior_mean = (sample_counts + alpha) / np.sum(sample_counts + alpha)
        
        final_calibrated_dist = {option: prob for option, prob in zip(options, posterior_mean)}
        
        return final_calibrated_dist
