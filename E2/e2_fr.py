"""French text for the E2 workbooks (codes — intents, workflow ids — stay unchanged)."""

INTENTS_FR = {
    "workflow": "Exécuter maintenant un traitement / une analyse / une inversion sur les données du levé.",
    "code": "Écrire un script Python qui utilise pyCSAMT (l'utilisateur l'exécutera lui-même).",
    "plot": "Produire une figure à partir des données du levé.",
    "question": "Expliquer un concept, une méthode ou ce que fait une fonction / un agent de pyCSAMT. Rien n'est exécuté.",
    "metrics": "Donner directement une valeur calculée sur un profil (strike, nombre de stations, gamme de fréquences...).",
    "meta": "Question sur l'assistant lui-même (salutations, capacités, liste des outils disponibles).",
    "clarify": "Trop ambigu pour agir : l'assistant doit d'abord poser une question.",
}

HEADERS_FR = {
    "task_id": "id_tache", "request": "requete", "line": "profil", "intent": "intention",
    "workflow": "workflow", "also_acceptable": "aussi_acceptable",
    "execution_allowed": "execution_autorisee", "unsupported": "non_pris_en_charge",
    "rationale": "justification",
}
YES_NO_FR = {"oui": "yes", "non": "no"}
LINES_FR_NONE = "aucun / non précisé"


def guide_fr(target_mix: list[tuple[str, int]]) -> list[tuple[str, str]]:
    return [
        ("Objectif", "Vous écrivez de NOUVELLES requêtes qu'un géophysicien pourrait taper à un assistant qui traite "
                     "des données MT/AMT avec le logiciel Python pyCSAMT, et vous indiquez quel est le bon comportement. "
                     "Vos requêtes forment un jeu de test indépendant : elles ne doivent pas être adaptées au système."),
        ("Données", "Le levé est l'AMT à source naturelle de Baohuashan, profils L18PLT, L22PLT, L26PLT, L30PLT, L34PLT "
                    "(fichiers EDI, 10 Hz à 10 kHz, 25 stations par profil). Vous pouvez citer un profil ou non."),
        ("Écrire naturellement", "Utilisez vos propres mots, comme vous le demanderiez vraiment. Variez la longueur, le "
                                 "vocabulaire, la précision et le niveau de langue. Écrivez les requêtes EN ANGLAIS (langue de "
                                 "l'assistant) ; les étiquettes et justifications peuvent être en français. Gardez les imprécisions ou demandes vagues si elles sont naturelles. Ne "
                                 "recopiez pas les formulations de la documentation de pyCSAMT ni des descriptions de workflows."),
        ("À NE PAS faire", "Ne regardez pas et n'utilisez pas l'assistant, ses exemples, ses fichiers de test ou des "
                           "réponses de modèles avant d'avoir terminé et renvoyé le classeur. Ne demandez pas aux "
                           "développeurs comment le système oriente les requêtes. Une requête par ligne ; pas de "
                           "quasi-doublons (reformuler une de vos propres lignes compte comme un doublon)."),
        ("Intention", "Choisissez exactement une intention (feuille « Taxonomie »). Demandez-vous : faut-il EXÉCUTER "
                      "quelque chose sur les données (workflow / plot), ÉCRIRE du code (code), EXPLIQUER (question), "
                      "CALCULER une valeur (metrics), ou l'assistant doit-il d'abord DEMANDER (clarify) ?"),
        ("Workflow", "Seulement pour les intentions workflow / code / plot : choisissez le workflow du registre qui fait "
                     "le mieux le travail (feuille « Taxonomie », avec sa description). Si plusieurs conviennent aussi "
                     "bien, mettez le meilleur dans « workflow » et les autres dans « aussi_acceptable » (séparés par "
                     "des virgules). Laissez vide pour question / metrics / meta / clarify."),
        ("Exécution autorisée", "oui = la requête est assez claire et sûre pour être exécutée sans demander à "
                                "l'utilisateur ; non = l'assistant doit demander ou ne doit rien exécuter (ambigu, "
                                "données manquantes, destructif, non pris en charge, ou simplement pas une demande "
                                "d'exécution)."),
        ("Non pris en charge", "oui si pyCSAMT ne sait pas faire ce qui est demandé (par exemple une méthode qu'il n'a "
                               "pas). Indiquez quand même l'intention."),
        ("Justification", "Une phrase courte : pourquoi cette étiquette. Obligatoire quand exécution autorisée = non "
                          "ou quand le choix était difficile."),
        ("Répartition visée", "Environ 120 lignes : " + ", ".join(f"{n} {i}" for i, n in target_mix)
                              + ". C'est un guide, pas un quota : le réalisme compte davantage."),
        ("Durée", "Environ 3 à 4 heures. Enregistrez souvent. Renvoyez le fichier au coordinateur seulement une fois terminé."),
    ]


SECOND_RATER_FR = ("Vous êtes le DEUXIÈME ÉVALUATEUR. Les requêtes sont déjà écrites (feuille « Requetes ») : ne les "
                   "modifiez pas. Étiquetez chacune de façon indépendante, sans voir les étiquettes de quelqu'un "
                   "d'autre, avec les mêmes règles.")

DESC_FR = {
    "ai_inversion": "Inversion 1-D par IA (EMInverter1D / CNN)",
    "batch": "Traitement par lots de plusieurs profils",
    "batch_export": "Produire et enregistrer un ensemble de figures standard",
    "code_gen": "Générer un script Python reproductible",
    "comparison": "Comparer des résultats d'inversion",
    "conventional_inversion": "Exécuter un projet explicite d'inversion physique conventionnelle",
    "converter": "Réexporter le levé en CSV / JSON / EDI",
    "coords": "Convertir les lat/lon des stations en coordonnées UTM",
    "corr_antisymmetrize": "Imposer l'antisymétrie hors diagonale pour l'inversion 2-D",
    "corr_coord_elevation": "Lisser l'altitude GPS bruitée le long du profil",
    "corr_coord_interpolate": "Compléter les coordonnées manquantes / nulles par interpolation",
    "corr_coord_projection": "Projeter les stations sur la droite de levé la mieux ajustée",
    "corr_coord_shift": "Appliquer un décalage uniforme (datum / GPS) à toutes les stations",
    "corr_coord_snap": "Ramener sur le profil les stations aberrantes hors ligne",
    "corr_coord_spacing": "Redistribuer les stations à espacement régulier",
    "corr_groom_bailey": "Supprimer la distorsion galvanique (gain / twist / shear de Groom-Bailey)",
    "corr_near_field": "Corriger l'impédance CSAMT de la contamination en champ proche",
    "corr_notch": "Filtre coupe-bande des harmoniques du secteur (50/60 Hz)",
    "corr_rotate_angle": "Tourner Z / tipper d'un angle fixe θ",
    "corr_rotate_profile": "Tourner Z pour aligner x sur l'azimut du profil",
    "corr_rotate_pt_strike": "Tourner selon le strike du tenseur de phase (Caldwell 2004)",
    "corr_rotate_strike": "Tourner chaque Z vers son strike géoélectrique estimé",
    "corr_smooth_logfreq": "Lissage du tenseur par noyau en log-fréquence",
    "corr_smooth_rho_phase": "Lissage polynomial des tendances ρ/φ (Z reconstruit de façon cohérente)",
    "corr_ss_ama": "Correction du static shift (moyenne spatiale AMA)",
    "corr_ss_bilateral": "Correction du static shift (filtre spatial bilatéral)",
    "corr_ss_emap": "Correction du static shift (filtre spatial EMAP de Hanning)",
    "corr_ss_loess": "Correction du static shift (régression locale LOESS)",
    "corr_ss_refmedian": "Correction du static shift (médiane de référence globale)",
    "corr_strat_freq_filter": "Stratagem : sélection de bande + masquage des données incohérentes",
    "corr_strat_full": "Chaîne Stratagem complète : QC → filtrage → static shift → bruit",
    "corr_strat_noise": "Chaîne de bruit Stratagem : coupe-bande + Hampel + lissage",
    "corr_strat_qc": "Rapport Stratagem de contrôle qualité par station",
    "corr_strat_static_shift": "Correction du static shift AMA native de Stratagem",
    "denoise": "Débruitage des données",
    "dimensionality": "Classification de dimensionnalité 1-D / 2-D / 3-D",
    "elevation": "Compléter l'altitude des stations via une API web",
    "ensemble_inversion": "Inversion 1-D d'ensemble avec incertitude",
    "field_inversion": "EDI → QC → static shift → rotation → inversion conventionnelle exécutée",
    "forward": "Modélisation directe (1D / 2D / 3D)",
    "freq_decimation": "Décimation en fréquence / sélection de périodes",
    "freq_editor": "QC des fréquences selon un indice de confiance (supprimer / masquer / récupérer)",
    "full": "Chaîne complète : du QC au rapport",
    "full_ai_workflow": "Chaîne complète assistée par IA",
    "hybrid_inversion": "Inversion en deux étapes : initialisation par IA + inversion physique",
    "interpretation": "Interprétation géologique",
    "inv1d": "Inversion 1-D par IA (EMInverter1D / CNN)",
    "inv2d": "Inversion IA 2-D d'un profil (U-Net)",
    "inv3d": "Inversion IA 3-D spatiale (GCN)",
    "inversion_eval": "Évaluer la qualité d'un résultat d'inversion",
    "inversion_prep": "Préparer les fichiers d'inversion Occam2D / ModEM",
    "joint_inversion": "Inversion conjointe multimodale (DRCNN)",
    "layered_model": "Construire et prévisualiser un modèle synthétique de résistivité 1-D",
    "mare2dem": "Préparation des fichiers d'inversion 2,5-D MARE2DEM",
    "modem": "Préparation des fichiers d'inversion 3-D ModEM",
    "occam2d": "Préparation des fichiers d'inversion 2-D Occam2D",
    "phase_analysis": "Analyse du tenseur de phase, du strike et de la dimensionnalité",
    "phase_psection": "Pseudo-section de la phase scalaire",
    "phase_tensor_map": "Carte géographique des ellipses du tenseur de phase",
    "pinn_inversion": "Inversion informée par la physique (PINN)",
    "pre_inversion": "Préparer les fichiers d'inversion Occam2D / ModEM",
    "pt_psection": "Pseudo-section des ellipses du tenseur de phase (Φ)",
    "pt_strip": "Bande d'ellipses du tenseur de phase d'une station en fonction de la période",
    "pt_strip_grid": "Bandes d'ellipses du tenseur de phase juxtaposées par profil",
    "qc": "Contrôle qualité et prétraitement des données",
    "report": "Générer le rapport du levé",
    "rhophi": "Courbes de sondage résistivité apparente / phase",
    "rotation": "Rotation du tenseur vers les axes principaux",
    "sensitivity": "Analyse de sensibilité de Bostick et profondeur d'investigation",
    "static_shift": "Détection et correction du static shift",
    "station_response": "Courbes de réponse en impédance par station (Bode)",
    "strike": "Analyse du strike géoélectrique (tableau par station)",
    "strike_profile": "Strike géoélectrique en fonction de la position des stations",
    "tipper": "Analyse du tipper / des flèches d'induction",
    "tipper_plot": "Figure des composantes du tipper / des flèches d'induction",
    "validator": "Liste de contrôle qualité par station",
}
