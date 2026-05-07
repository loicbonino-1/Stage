import os
from sklearn.metrics import classification_report
from evaluation import afficher_resultats, evaluer_session_actuelle, afficher_resultats_sklearn
from moteur import (
    classifier_toutes_les_ip,
    extraire_features,
    CRITERES_CONFIG,
    FEATURES,
    entrainer_modele,
    classifier_avec_sklearn,
    afficher_comparaison,
)
from outils import initialiser_donnees, charger_modele

# ============================================================
# CONSTANTES
# ============================================================

IPS_HUMAINES_CONNUES = ["172.20.0.1", "160.98.117.151", "20.61.126.214", "34.38.79.180"]
dossier_data = "data"


# ============================================================
# FONCTIONS UTILITAIRES
# ============================================================

def lister_fichiers():
    """Retourne la liste des fichiers JSON dans le dossier data."""
    return [f for f in os.listdir(dossier_data) if f.endswith(".json")]


def choisir_fichier(fichiers, message):
    """Affiche la liste des fichiers et retourne le chemin du fichier choisi."""
    print(f"\n{message}")
    for i, nom in enumerate(fichiers):
        print(f"{i+1} : {nom}")
    choix = int(input("Votre choix : ")) - 1
    return os.path.join(dossier_data, fichiers[choix])


def choisir_type_fichier(nom_fichier):
    """Demande à l'utilisateur ce que contient le fichier."""
    print(f"\nCe fichier ({nom_fichier}) contient quoi ?")
    print("1 : Des BOTS")
    print("2 : Des HUMAINS")
    print("3 : Un MELANGE (logs réels)")
    return input("Votre choix : ")


def evaluer(resultats, type_contenu):
    """Lance l'évaluation selon le type de contenu du fichier."""
    if type_contenu == "1":
        evaluer_session_actuelle(resultats, "BOT")

    elif type_contenu == "2":
        evaluer_session_actuelle(resultats, "HUMAIN")

    elif type_contenu == "3":
        y_vrai   = []
        y_predit = []

        for ip, bilan in resultats.items():
            reelle = "HUMAIN" if ip in IPS_HUMAINES_CONNUES else "BOT"
            y_vrai.append(reelle)
            y_predit.append(bilan["categorie"])

        print("\n--- ÉVALUATION MIXTE ---")
        print(classification_report(y_vrai, y_predit, zero_division=0))


def obtenir_modele(fichiers):
    print("\nVoulez-vous utiliser un modèle sauvegardé ou en entraîner un nouveau ?")
    print("1 : Charger un modèle existant")
    print("2 : Entraîner un nouveau modèle")
    choix = input("Votre choix : ")

    if choix == "1":
        modele, nom_algo = charger_modele()

        # si aucun modèle dispo, on est obligé d'en entraîner un
        if modele is None:
            print("Aucun modèle disponible, lancement de l'entraînement...")
            modele, nom_algo = entrainer_modele(fichiers, dossier_data)

    else:
        modele, nom_algo = entrainer_modele(fichiers, dossier_data)

    return modele, nom_algo

# ============================================================
# OPTIONS DU MENU
# ============================================================

def option_analyser_vote(fichiers):
    """Analyse un fichier avec le système de vote manuel."""
    chemin = choisir_fichier(fichiers, "Fichier à analyser :")
    type_contenu = choisir_type_fichier(os.path.basename(chemin))

    donnees  = initialiser_donnees(chemin)
    resultats = classifier_toutes_les_ip(donnees)

    afficher_resultats(resultats)
    evaluer(resultats, type_contenu)


def option_analyser_sklearn(fichiers):
    """Analyse un fichier avec sklearn."""
    chemin = choisir_fichier(fichiers, "Fichier à analyser :")
    type_contenu = choisir_type_fichier(os.path.basename(chemin))

    donnees = initialiser_donnees(chemin)
    modele, nom_algo  = obtenir_modele(fichiers)

    resultats_sklearn = classifier_avec_sklearn(donnees, modele)

    # On convertit au format attendu par evaluer()
    # classifier_avec_sklearn retourne {"categorie": ..., "features": ...}
    # evaluer() a besoin de {"categorie": ...}
    afficher_resultats_sklearn(resultats_sklearn)
    evaluer(resultats_sklearn, type_contenu)


def option_analyser_comparaison(fichiers):
    """Analyse un fichier avec les deux approches et affiche les différences."""
    chemin = choisir_fichier(fichiers, "Fichier à analyser :")
    type_contenu = choisir_type_fichier(os.path.basename(chemin))

    donnees   = initialiser_donnees(chemin)
    modele, nom_algo    = obtenir_modele(fichiers)

    resultats_vote    = classifier_toutes_les_ip(donnees)
    resultats_sklearn = classifier_avec_sklearn(donnees, modele)

    print("\n--- RÉSULTATS VOTE ---")
    afficher_resultats(resultats_vote)
    evaluer(resultats_vote, type_contenu)

    print("\n--- RÉSULTATS SKLEARN ---")
    afficher_resultats_sklearn(resultats_sklearn)
    evaluer(resultats_sklearn, type_contenu)

    afficher_comparaison(resultats_vote, resultats_sklearn)


def option_entrainer(fichiers):
    """Entraîne un nouveau modèle et le sauvegarde."""
    entrainer_modele(fichiers, dossier_data)


def option_lab(fichiers):
    """Ouvre le lab sklearn."""
    from labo import lancer_lab

    chemin_bots    = choisir_fichier(fichiers, "Fichier BOTS :")
    chemin_humains = choisir_fichier(fichiers, "Fichier HUMAINS :")

    donnees_bots    = initialiser_donnees(chemin_bots,    verbose=False)
    donnees_humains = initialiser_donnees(chemin_humains, verbose=False)

    lancer_lab(donnees_bots, donnees_humains)


# ============================================================
# MENU PRINCIPAL
# ============================================================

def afficher_menu():
    print("\n" + "═" * 40)
    print(" MENU PRINCIPAL")
    print("═" * 40)
    print("1 : Analyser un fichier         (vote manuel)")
    print("2 : Analyser un fichier         (sklearn)")
    print("3 : Analyser un fichier         (vote + sklearn côte à côte)")
    print("4 : Entraîner et sauvegarder un modèle")
    print("5 : Lab sklearn")
    print("0 : Quitter")


def main():
    fichiers = lister_fichiers()

    continuer = True
    while continuer:
        afficher_menu()
        choix = input("\nVotre choix : ")

        if choix == "1":
            option_analyser_vote(fichiers)
        elif choix == "2":
            option_analyser_sklearn(fichiers)
        elif choix == "3":
            option_analyser_comparaison(fichiers)
        elif choix == "4":
            option_entrainer(fichiers)
        elif choix == "5":
            option_lab(fichiers)
        elif choix == "0":
            continuer = False
        else:
            print("Choix invalide.")


main()