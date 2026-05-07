import os
from evaluation import afficher_resultats, evaluer_session_actuelle
from moteur import classifier_toutes_les_ip, extraire_features, CRITERES_CONFIG, FEATURES, entrainer_modele, \
    classifier_avec_sklearn, afficher_comparaison
from outils import initialiser_donnees

#liste ip humaines connues
IPS_HUMAINES_CONNUES = ["172.20.0.1", "160.98.117.151", "20.61.126.214", "34.38.79.180"]

# Lister  contenu dossier data
dossier_data = "data"
fichiers = [f for f in os.listdir(dossier_data) if f.endswith(".json")]

print("═" * 30)
print(" QUE VOULEZ-VOUS FAIRE ? ")
print("═" * 30)
print("1 : Analyser un fichier")
print("2 : Aller directement au lab sklearn")

choix_mode = input("\nVotre choix : ")

if choix_mode == "2":
    # On saute toute l'analyse et on va direct au lab
    from labo import lancer_lab

    print("\nFichier BOTS :")
    for i, nom in enumerate(fichiers):
        print(f"{i+1} : {nom}")
    choix_bots = int(input("Votre choix : ")) - 1
    donnees_bots = initialiser_donnees(os.path.join(dossier_data, fichiers[choix_bots]), verbose=False)

    print("\nFichier HUMAINS :")
    for i, nom in enumerate(fichiers):
        print(f"{i+1} : {nom}")
    choix_humains = int(input("Votre choix : ")) - 1
    donnees_humains = initialiser_donnees(os.path.join(dossier_data, fichiers[choix_humains]), verbose=False)

    lancer_lab(donnees_bots, donnees_humains)
    exit()

print("═" * 30)
print(" FICHIERS TROUVÉS DANS /DATA ")
print("═" * 30)

# liste
for i, nom in enumerate(fichiers):
    print(f"{i + 1} : {nom}")

# Choix
choix = int(input("\nQuel numéro de fichier analyser ? ")) - 1
nom_selectionne = fichiers[choix]
chemin_complet = os.path.join(dossier_data, nom_selectionne)

# vérité terrain pour matrice
print(f"\nCe fichier ({nom_selectionne}) contient quoi ?")
print("1 : Des BOTS")
print("2 : Des HUMAINS")
print("3 : Un MELANGE ( logs réels )")
choix = input("Votre choix : ")


# 4. Lancement du reste du script
print(f"\n--- Analyse de {nom_selectionne} ---\n")


# 1. On prépare les données
donnees = initialiser_donnees(chemin_complet)

# 2. On lance la classification
resultats = classifier_toutes_les_ip(donnees)

# 3. On affiche
afficher_resultats(resultats)

# 4. evaluation
if choix == "1":
    verite_attendue = "BOT"
    evaluer_session_actuelle(resultats, verite_attendue)
elif choix == "2":
    verite_attendue = "HUMAIN"
    evaluer_session_actuelle(resultats, verite_attendue)
elif choix == "3":
    # CAS MIXTE
    y_vrai = []
    y_predit = []

    for ip, bilan in resultats.items():
        # Si dans la liste HUMAIN, sinon BOT
        reelle = "HUMAIN" if ip in IPS_HUMAINES_CONNUES else "BOT"

        y_vrai.append(reelle)
        y_predit.append(bilan["categorie"])

    # version modifiée
    print("\n--- ÉVALUATION MIXTE ---")

    from sklearn.metrics import classification_report

    print(classification_report(y_vrai, y_predit, zero_division=0))

# ============================================================
#  sklearn

# dans le menu principal, après l'analyse de fichier :

print("\nVoulez-vous ouvrir le lab sklearn ?")
print("1 : Oui")
print("2 : Non")
choix_lab = input("Votre choix : ")

if choix_lab == "1":
    from labo import lancer_lab
    from outils import initialiser_donnees

    print("\nFichier BOTS :")
    for i, nom in enumerate(fichiers):
        print(f"{i+1} : {nom}")
    choix_bots = int(input("Votre choix : ")) - 1
    donnees_bots = initialiser_donnees(os.path.join(dossier_data, fichiers[choix_bots]), verbose=False)

    print("\nFichier HUMAINS :")
    for i, nom in enumerate(fichiers):
        print(f"{i+1} : {nom}")
    choix_humains = int(input("Votre choix : ")) - 1
    donnees_humains = initialiser_donnees(os.path.join(dossier_data, fichiers[choix_humains]), verbose=False)

    lancer_lab(donnees_bots, donnees_humains)


print("\nVoulez-vous classifier avec sklearn en plus du vote ?")
print("1 : Oui")
print("2 : Non")
choix_sklearn2 = input("Votre choix : ")

if choix_sklearn2 == "1":
    modele = entrainer_modele(fichiers, dossier_data)
    resultats_sklearn = classifier_avec_sklearn(donnees, modele)
    afficher_comparaison(resultats, resultats_sklearn)