from sklearn.metrics import confusion_matrix, classification_report

def afficher_resultats(resultats):
    # Tri par score (le score que nous avons ajouté dans la réponse précédente)
    ips_triees = sorted(resultats, key=lambda ip: resultats[ip].get("score", 0), reverse=True)

    print(f"\n{'═' * 75}")
    print(f"{'IP':<20} {'Score':>5}  {'Catégorie':<10}  Détail")
    print(f"{'═' * 75}")

    for ip in ips_triees:
        score     = resultats[ip].get("score", 0)
        categorie = resultats[ip]["categorie"]
        details   = resultats[ip]["details"]

        # Nouvelle logique pour extraire les infos du dictionnaire de détails
        non_nuls = []
        for d in details:
            if d["score_brut"] != 0:
                nom_court = d["critere"].replace('critere_', '')
                valeur = d["score_brut"]
                non_nuls.append(f"{nom_court}={valeur:+d}")

        resume = " | ".join(non_nuls) if non_nuls else "aucun signal"
        print(f"{ip:<20} {score:>5}  {categorie:<10}  {resume}")

    print(f"{'═' * 75}")
    nb_bots     = sum(1 for r in resultats.values() if r["categorie"] == "BOT")
    nb_suspects = sum(1 for r in resultats.values() if r["categorie"] == "SUSPECT")
    nb_humains  = sum(1 for r in resultats.values() if r["categorie"] == "HUMAIN")
    print(f"BOT: {nb_bots}  |  SUSPECT: {nb_suspects}  |  HUMAIN: {nb_humains}")

def afficher_resultats_sklearn(resultats_sklearn):
    """
    Affichage simplifié pour les résultats sklearn.
    Pas de détail de vote, juste l'IP et la catégorie prédite.
    """
    print("═" * 55)
    print(f"  {'IP':<22} {'Catégorie':<15} {'Features'}")
    print("═" * 55)

    for ip, bilan in resultats_sklearn.items():
        categorie = bilan["categorie"]
        features  = [f"{v:.2f}" for v in bilan["features"]]
        print(f"  {ip:<22} {categorie:<15} {features}")

    print("═" * 55)

    nb_bots    = sum(1 for b in resultats_sklearn.values() if b["categorie"] == "BOT")
    nb_humains = sum(1 for b in resultats_sklearn.values() if b["categorie"] == "HUMAIN")
    print(f"BOT: {nb_bots}  |  HUMAIN: {nb_humains}")

def evaluer_session_actuelle(resultats, etiquette_reelle):
    """
    resultats: le dico renvoyé par classifier_toutes_les_ip
    etiquette_reelle: BOT ou HUMAIN prediction
    """
    y_true = [etiquette_reelle] * len(resultats)
    y_pred = [bilan["categorie"] for bilan in resultats.values()]

    classes = ["BOT", "SUSPECT", "HUMAIN"]

    print(f"\n--- ÉVALUATION POUR LA SOURCE : {etiquette_reelle} ---")
    print(classification_report(y_true, y_pred, labels=classes, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=classes)
    print("Matrice de Confusion (lignes: vérité, col: prédiction) :")
    print(f"        BOT/SUSP/HUM")
    print(f"Réel {etiquette_reelle[:1]} : {cm[classes.index(etiquette_reelle)]}")