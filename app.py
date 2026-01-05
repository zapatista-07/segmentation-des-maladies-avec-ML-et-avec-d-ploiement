from flask import Flask, request, jsonify, render_template_string
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# ═══════════════════════════════════════════════════════════
# CHARGER LE MODÈLE K-PROTOTYPES
# ═══════════════════════════════════════════════════════════

try:
    with open('diabetes_model.pkl', 'rb') as f:
        model_data = pickle.load(f)
    
    model = model_data['model']  # K-Prototypes
    model_type = model_data['model_type']
    scaler = model_data['scaler']
    features = model_data['features']
    numerical_cols = model_data['numerical_cols']
    categorical_cols = model_data['categorical_cols']
    categorical_indices = model_data['categorical_indices']
    cluster_profiles = model_data['cluster_profiles']
    
    print("\n" + "="*60)
    print("✅ MODÈLE K-PROTOTYPES CHARGÉ AVEC SUCCÈS!")
    print("="*60)
    print(f"   Type: {model_type}")
    print(f"   Features: {features}")
    print(f"   Clusters: {model_data['n_clusters']}")
    print(f"   Silhouette: {model_data['silhouette_score']:.4f}")
    print(f"   Gamma: {model_data['gamma']}")
    print("="*60 + "\n")
    
except FileNotFoundError:
    print("\n" + "="*60)
    print("❌ ERREUR: diabetes_model.pkl introuvable!")
    print("="*60)
    print("💡 Place le fichier diabetes_model.pkl dans ce dossier")
    print("="*60 + "\n")
    model = None

# ═══════════════════════════════════════════════════════════
# CONFIGURATION DES CLUSTERS
# ═══════════════════════════════════════════════════════════

CLUSTER_NAMES = {
    0: "Haut Risque",
    1: "Risque Modéré", 
    2: "Faible Risque"
}

CLUSTER_DESCRIPTIONS = {
    0: "Profil à haut risque avec IMC élevé et comorbidités multiples. Surveillance médicale urgente recommandée.",
    1: "Profil de risque modéré. Adoption d'un mode de vie plus sain conseillée.",
    2: "Profil sain avec faible risque. Continuer les bonnes habitudes."
}

CLUSTER_COLORS = {
    0: "#ef4444",  # Rouge
    1: "#f59e0b",  # Orange
    2: "#10b981"   # Vert
}

# ═══════════════════════════════════════════════════════════
# TEMPLATE HTML
# ═══════════════════════════════════════════════════════════

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Segmentation Diabète - K-Prototypes ML</title>
    <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="bg-gradient-to-br from-blue-50 to-indigo-100 min-h-screen">
    <div class="container mx-auto px-4 py-8 max-w-7xl">
        
        <!-- Header -->
        <div class="bg-white rounded-xl shadow-lg p-6 mb-8">
            <div class="flex items-center justify-between">
                <div>
                    <h1 class="text-3xl font-bold text-gray-800 mb-2">
                        🏥 Système de Segmentation Diabète
                    </h1>
                    <p class="text-gray-600">
                        Modèle K-Prototypes - Variables mixtes (numériques + catégorielles)
                    </p>
                </div>
                <div class="hidden md:block">
                    <div class="bg-indigo-100 rounded-lg p-4 text-center">
                        <div class="text-2xl font-bold text-indigo-600">3</div>
                        <div class="text-xs text-indigo-800">Clusters</div>
                    </div>
                </div>
            </div>
        </div>

        <div class="grid lg:grid-cols-2 gap-8">
            
            <!-- Formulaire -->
            <div class="bg-white rounded-xl shadow-lg p-6">
                <h2 class="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
                    📝 Données Patient
                </h2>
                
                <form id="patientForm" class="space-y-4">
                    
                    <!-- Hypertension -->
                    <div class="bg-gray-50 p-4 rounded-lg">
                        <label class="block text-sm font-medium text-gray-700 mb-2">
                            💓 Hypertension (HighBP)
                        </label>
                        <select name="HighBP" class="w-full px-4 py-2 border rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition">
                            <option value="0">Non</option>
                            <option value="1">Oui</option>
                        </select>
                    </div>

                    <!-- Cholestérol -->
                    <div class="bg-gray-50 p-4 rounded-lg">
                        <label class="block text-sm font-medium text-gray-700 mb-2">
                            🩸 Cholestérol élevé (HighChol)
                        </label>
                        <select name="HighChol" class="w-full px-4 py-2 border rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition">
                            <option value="0">Non</option>
                            <option value="1">Oui</option>
                        </select>
                    </div>

                    <!-- BMI -->
                    <div class="bg-gray-50 p-4 rounded-lg">
                        <label class="block text-sm font-medium text-gray-700 mb-2">
                            ⚖️ BMI (Indice de masse corporelle): <span id="bmiValue" class="font-bold text-indigo-600">25</span>
                        </label>
                        <input type="range" name="BMI" min="15" max="50" value="25" step="0.5"
                               class="w-full h-2 bg-indigo-200 rounded-lg appearance-none cursor-pointer" 
                               oninput="updateBMI(this.value)">
                        <div class="flex justify-between text-xs text-gray-500 mt-1">
                            <span>15 (Sous-poids)</span>
                            <span>25 (Normal)</span>
                            <span>50 (Obésité)</span>
                        </div>
                        <div id="bmiCategory" class="text-center mt-2 text-sm font-semibold"></div>
                    </div>

                    <!-- Fumeur -->
                    <div class="bg-gray-50 p-4 rounded-lg">
                        <label class="block text-sm font-medium text-gray-700 mb-2">
                            🚬 Fumeur (Smoker)
                        </label>
                        <select name="Smoker" class="w-full px-4 py-2 border rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition">
                            <option value="0">Non</option>
                            <option value="1">Oui</option>
                        </select>
                    </div>

                    <!-- Alcool -->
                    <div class="bg-gray-50 p-4 rounded-lg">
                        <label class="block text-sm font-medium text-gray-700 mb-2">
                            🍺 Consommation excessive d'alcool
                        </label>
                        <select name="HvyAlcoholConsump" class="w-full px-4 py-2 border rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition">
                            <option value="0">Non</option>
                            <option value="1">Oui</option>
                        </select>
                    </div>

                    <!-- Maladie cardiaque -->
                    <div class="bg-gray-50 p-4 rounded-lg">
                        <label class="block text-sm font-medium text-gray-700 mb-2">
                            ❤️ Maladie cardiaque ou crise
                        </label>
                        <select name="HeartDiseaseorAttack" class="w-full px-4 py-2 border rounded-lg focus:ring-2 focus:ring-indigo-500 focus:border-transparent transition">
                            <option value="0">Non</option>
                            <option value="1">Oui</option>
                        </select>
                    </div>

                    <!-- Santé générale -->
                    <div class="bg-gray-50 p-4 rounded-lg">
                        <label class="block text-sm font-medium text-gray-700 mb-2">
                            🏃 Santé générale: <span id="genhlthValue" class="font-bold text-indigo-600">3</span>
                        </label>
                        <input type="range" name="GenHlth" min="1" max="5" value="3" 
                               class="w-full h-2 bg-indigo-200 rounded-lg appearance-none cursor-pointer" 
                               oninput="document.getElementById('genhlthValue').textContent = this.value">
                        <div class="flex justify-between text-xs text-gray-500 mt-1">
                            <span>1 (Excellent)</span>
                            <span>3 (Moyen)</span>
                            <span>5 (Mauvais)</span>
                        </div>
                    </div>

                    <!-- Bouton -->
                    <button type="submit" 
                            class="w-full bg-gradient-to-r from-indigo-600 to-purple-600 text-white py-4 rounded-lg font-bold text-lg hover:from-indigo-700 hover:to-purple-700 transition duration-200 transform hover:scale-105 shadow-lg">
                        🔍 Analyser le Profil
                    </button>
                </form>
            </div>

            <!-- Résultats -->
            <div class="bg-white rounded-xl shadow-lg p-6">
                <h2 class="text-xl font-bold text-gray-800 mb-4 flex items-center gap-2">
                    📊 Résultats de l'Analyse
                </h2>
                
                <!-- Résultats -->
                <div id="results" class="hidden space-y-4">
                    <div id="clusterCard" class="p-5 rounded-lg border-l-4 shadow">
                        <h3 class="text-2xl font-bold mb-2" id="clusterName"></h3>
                        <p class="text-sm text-gray-700 mb-4" id="clusterDesc"></p>
                        
                        <div class="space-y-3">
                            <div class="flex justify-between items-center p-3 bg-gray-50 rounded-lg">
                                <span class="text-gray-600 font-medium">Score de risque</span>
                                <span class="font-bold text-xl" id="riskScore"></span>
                            </div>
                            <div class="flex justify-between items-center p-3 bg-red-50 rounded-lg">
                                <span class="text-gray-600 font-medium">Risque diabète</span>
                                <span class="font-bold text-2xl text-red-600" id="diabetesRisk"></span>
                            </div>
                            <div class="flex justify-between items-center p-3 bg-blue-50 rounded-lg">
                                <span class="text-gray-600 font-medium">Cluster assigné</span>
                                <span class="font-bold text-lg" id="clusterNum"></span>
                            </div>
                        </div>
                    </div>

                    <!-- Indicateur visuel -->
                    <div class="border-2 rounded-lg p-4 bg-gradient-to-br from-gray-50 to-gray-100">
                        <h4 class="font-semibold mb-3 text-gray-700 flex items-center gap-2">
                            📈 Indicateur de risque
                        </h4>
                        <div class="flex gap-1 h-12 rounded-lg overflow-hidden shadow-md">
                            <div class="flex-1 bg-green-500 flex items-center justify-center text-white text-xs font-bold">
                                <div class="text-center">
                                    <div>Faible</div>
                                    <div class="text-[10px] opacity-80">0-10%</div>
                                </div>
                            </div>
                            <div class="flex-1 bg-yellow-500 flex items-center justify-center text-white text-xs font-bold">
                                <div class="text-center">
                                    <div>Modéré</div>
                                    <div class="text-[10px] opacity-80">10-20%</div>
                                </div>
                            </div>
                            <div class="flex-1 bg-red-500 flex items-center justify-center text-white text-xs font-bold">
                                <div class="text-center">
                                    <div>Élevé</div>
                                    <div class="text-[10px] opacity-80">20%+</div>
                                </div>
                            </div>
                        </div>
                        <div class="mt-4 relative">
                            <div class="h-3 bg-gradient-to-r from-green-400 via-yellow-400 to-red-500 rounded-full shadow-inner"></div>
                            <div id="riskMarker" class="absolute h-8 w-8 bg-gray-900 rounded-full shadow-xl border-4 border-white -mt-6 flex items-center justify-center" 
                                 style="left: 50%; transition: left 0.5s ease;">
                                <div class="text-white text-xs font-bold">●</div>
                            </div>
                        </div>
                    </div>

                    <!-- Recommandations -->
                    <div class="border-2 rounded-lg p-4 bg-gradient-to-br from-blue-50 to-indigo-50 border-blue-200">
                        <h4 class="font-semibold mb-2 text-blue-900 flex items-center gap-2">
                            <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"></path>
                            </svg>
                            Recommandation Médicale
                        </h4>
                        <p class="text-sm text-blue-800 leading-relaxed" id="recommendation"></p>
                    </div>
                </div>

                <!-- Loading -->
                <div id="loading" class="hidden text-center py-16">
                    <div class="inline-block animate-spin rounded-full h-20 w-20 border-4 border-indigo-600 border-t-transparent"></div>
                    <p class="mt-6 text-gray-600 font-medium text-lg">Analyse en cours...</p>
                    <p class="mt-2 text-gray-500 text-sm">Calcul du profil de risque</p>
                </div>

                <!-- Placeholder -->
                <div id="placeholder" class="text-center py-20 text-gray-400">
                    <svg class="mx-auto h-24 w-24 mb-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z"></path>
                    </svg>
                    <p class="font-medium text-lg">Remplissez le formulaire</p>
                    <p class="text-sm mt-2">pour obtenir une analyse complète du profil de risque</p>
                </div>
            </div>
        </div>

        <!-- Footer -->
        <div class="mt-8 text-center text-gray-500 text-sm">
            <p>🤖 Modèle K-Prototypes | Variables mixtes | Déployé avec Flask</p>
            <p class="mt-1">Machine Learning pour la prévention du diabète</p>
        </div>
    </div>

    <script>
        // Fonction pour mettre à jour le BMI
        function updateBMI(value) {
            document.getElementById('bmiValue').textContent = value;
            const bmiCat = document.getElementById('bmiCategory');
            
            if (value < 18.5) {
                bmiCat.textContent = '📉 Sous-poids';
                bmiCat.className = 'text-center mt-2 text-sm font-semibold text-blue-600';
            } else if (value < 25) {
                bmiCat.textContent = '✅ Normal';
                bmiCat.className = 'text-center mt-2 text-sm font-semibold text-green-600';
            } else if (value < 30) {
                bmiCat.textContent = '⚠️ Surpoids';
                bmiCat.className = 'text-center mt-2 text-sm font-semibold text-yellow-600';
            } else {
                bmiCat.textContent = '🚨 Obésité';
                bmiCat.className = 'text-center mt-2 text-sm font-semibold text-red-600';
            }
        }
        
        // Initialiser le BMI au chargement
        updateBMI(25);
        
        // Soumission du formulaire
        document.getElementById('patientForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            document.getElementById('placeholder').classList.add('hidden');
            document.getElementById('results').classList.add('hidden');
            document.getElementById('loading').classList.remove('hidden');
            
            const formData = new FormData(e.target);
            const data = Object.fromEntries(formData.entries());
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.success) {
                    document.getElementById('loading').classList.add('hidden');
                    document.getElementById('results').classList.remove('hidden');
                    
                    const card = document.getElementById('clusterCard');
                    card.style.backgroundColor = result.color + '10';
                    card.style.borderLeftColor = result.color;
                    
                    document.getElementById('clusterName').textContent = result.cluster_name;
                    document.getElementById('clusterName').style.color = result.color;
                    document.getElementById('clusterDesc').textContent = result.description;
                    document.getElementById('riskScore').textContent = result.risk_score;
                    document.getElementById('diabetesRisk').textContent = result.diabetes_risk + '%';
                    document.getElementById('clusterNum').textContent = 'Cluster ' + result.cluster;
                    document.getElementById('recommendation').textContent = result.recommendation;
                    
                    // Positionner le marqueur (échelle 0-30%)
                    const markerPos = Math.min((result.diabetes_risk / 30) * 100, 100);
                    document.getElementById('riskMarker').style.left = markerPos + '%';
                    
                    // Scroll vers les résultats sur mobile
                    document.getElementById('results').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                } else {
                    alert('❌ Erreur: ' + result.error);
                    document.getElementById('loading').classList.add('hidden');
                    document.getElementById('placeholder').classList.remove('hidden');
                }
            } catch (error) {
                alert('❌ Erreur de connexion: ' + error);
                document.getElementById('loading').classList.add('hidden');
                document.getElementById('placeholder').classList.remove('hidden');
            }
        });
    </script>
</body>
</html>
"""

# ═══════════════════════════════════════════════════════════
# ROUTES FLASK
# ═══════════════════════════════════════════════════════════

@app.route('/')
def home():
    """Page d'accueil"""
    return render_template_string(HTML_TEMPLATE)


@app.route('/predict', methods=['POST'])
def predict():
    """API de prédiction avec K-Prototypes"""
    if model is None:
        return jsonify({
            'success': False,
            'error': 'Modèle non chargé. Placez diabetes_model.pkl dans le dossier.'
        }), 500
    
    try:
        data = request.get_json()
        
        # Créer DataFrame
        input_data = pd.DataFrame([{
            'HighBP': int(data.get('HighBP', 0)),
            'HighChol': int(data.get('HighChol', 0)),
            'BMI': float(data.get('BMI', 25)),
            'Smoker': int(data.get('Smoker', 0)),
            'HvyAlcoholConsump': int(data.get('HvyAlcoholConsump', 0)),
            'HeartDiseaseorAttack': int(data.get('HeartDiseaseorAttack', 0)),
            'GenHlth': int(data.get('GenHlth', 3))
        }])
        
        # Standardiser les numériques
        input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])
        
        # Convertir en array
        X_input = input_data[features].values
        
        # Prédire avec K-Prototypes
        cluster = int(model.predict(X_input, categorical=categorical_indices)[0])
        
        # Score de risque
        risk_score = (
            int(data.get('HighBP', 0)) * 2.5 +
            int(data.get('HighChol', 0)) * 2.0 +
            (float(data.get('BMI', 25)) > 30) * 3.0 +
            (float(data.get('BMI', 25)) > 35) * 1.5 +
            int(data.get('Smoker', 0)) * 1.5 +
            int(data.get('HvyAlcoholConsump', 0)) * 1.0 +
            int(data.get('HeartDiseaseorAttack', 0)) * 3.5 +
            int(data.get('GenHlth', 3)) * 1.0
        )
        
        # Taux de diabète
        diabetes_risk = cluster_profiles['Diabetes_binary'][cluster] * 100
        
        # Recommandation personnalisée
        if diabetes_risk > 20:
            recommendation = "Surveillance médicale urgente recommandée. Consultez votre médecin rapidement pour un bilan complet et un suivi personnalisé."
        elif diabetes_risk > 10:
            recommendation = "Risque modéré détecté. Adoptez un mode de vie plus sain : activité physique régulière (150 min/semaine), alimentation équilibrée, gestion du stress."
        else:
            recommendation = "Faible risque actuellement. Continuez vos bonnes habitudes de vie et maintenez un suivi médical régulier annuel."
        
        response = {
            'success': True,
            'cluster': cluster,
            'cluster_name': CLUSTER_NAMES.get(cluster, f"Cluster {cluster}"),
            'description': CLUSTER_DESCRIPTIONS.get(cluster, ""),
            'color': CLUSTER_COLORS.get(cluster, "#6b7280"),
            'risk_score': round(risk_score, 2),
            'diabetes_risk': round(diabetes_risk, 1),
            'recommendation': recommendation
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


@app.route('/health')
def health():
    """Endpoint de santé"""
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'model_type': model_type if model else None,
        'features': features if model else None
    })


@app.route('/api/info')
def api_info():
    """Informations sur le modèle"""
    if model is None:
        return jsonify({'error': 'Modèle non chargé'}), 500
    
    return jsonify({
        'algorithm': 'K-Prototypes',
        'n_clusters': model_data['n_clusters'],
        'features': features,
        'numerical_features': numerical_cols,
        'categorical_features': categorical_cols,
        'silhouette_score': model_data['silhouette_score'],
        'gamma': model_data['gamma'],
        'cluster_profiles': cluster_profiles,
        'diabetes_rates': model_data['diabetes_rates']
    })


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 SERVEUR FLASK - SEGMENTATION DIABÈTE K-PROTOTYPES")
    print("="*60)
    print("📍 URL Locale: http://127.0.0.1:5000")
    print("📍 URL Réseau: http://0.0.0.0:5000")
    print("💡 Appuie sur Ctrl+C pour arrêter le serveur")
    print("="*60 + "\n")
    
    if model:
        print("✅ Modèle K-Prototypes chargé et prêt!")
        print(f"   Features: {len(features)}")
        print(f"   - Numériques: {numerical_cols}")
        print(f"   - Catégorielles: {categorical_cols}")
        print(f"   Silhouette Score: {model_data['silhouette_score']:.4f}")
    else:
        print("⚠️  ATTENTION: Modèle non chargé!")
        print("   Place diabetes_model.pkl dans ce dossier")
    
    print("\n" + "="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)