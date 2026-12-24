/** French labels for the figures. The build stops if a label has no translation. */
export const labels: Record<string, string> = {
  'What the sensors show': 'Ce que montrent les capteurs', 'turbine temperature': 'température de turbine', 'compressor pressure': 'pression du compresseur', 'fuel flow ratio': 'débit de carburant relatif',
  'first flight': 'premier vol', 'failure, 192 cycles': 'panne, 192 cycles', 'last 30 cycles': '30 derniers cycles', '150 features': '150 variables', 'random forest': 'forêt aléatoire', 'or XGBoost': 'ou XGBoost',
  'Probability of failure within 30 cycles': 'Probabilité de panne d’ici 30 cycles', '120 cycles left': 'encore 120 cycles', failure: 'panne', 'alarm level': 'seuil d’alarme',
  'Split by engine': 'Division par moteur', 'Split by row': 'Division par ligne', 'an engine never seen before': 'un moteur jamais vu', 'neighbours are almost identical': 'les voisins sont presque identiques',
  'F1 = 0.872': 'F1 = 0,872', 'F1 = 0.943': 'F1 = 0,943', training: 'entraînement', validation: 'validation',
  'One sensor, last 110 cycles': 'Un capteur, 110 derniers cycles', 'measured value': 'valeur mesurée', 'mean and spread over 10 cycles': 'moyenne et dispersion sur 10 cycles', 'Six features from it': 'Six variables calculées',
  'mean over 5 cycles': 'moyenne sur 5 cycles', 'spread over 5 cycles': 'dispersion sur 5 cycles', 'mean over 10 cycles': 'moyenne sur 10 cycles', 'spread over 10 cycles': 'dispersion sur 10 cycles',
  'weighted mean, recent first': 'moyenne pondérée, récent d’abord', 'change since last cycle': 'variation depuis le dernier cycle', '7 values per sensor with the measurement': '7 valeurs par capteur avec la mesure',
  'probability of failure': 'probabilité de panne', 'first alarm of each engine': 'première alarme de chaque moteur', 'cycles left before failure': 'cycles restants avant la panne',
  'recall: failures caught': 'rappel : pannes détectées', 'precision: alarms that are right': 'précision : alarmes justifiées', 'Per 100 dangerous cycles': 'Sur 100 cycles dangereux',
  'level 0.2': 'seuil 0,2', 'level 0.5': 'seuil 0,5', 'level 0.8': 'seuil 0,8', '94 caught': '94 détectés', '89 caught': '89 détectés', '85 caught': '85 détectés',
  '1 alarm in 5 is false': '1 sur 5 est fausse', '1 in 7 is false': '1 sur 7 est fausse', '1 in 11 is false': '1 sur 11 est fausse',
  'bypass ratio': 'taux de dilution', 'bleed enthalpy': 'enthalpie de prélèvement', 'compressor temperature': 'température compresseur', 'turbine coolant bleed': 'refroidissement turbine', 'core speed': 'vitesse du noyau', 'fan temperature': 'température soufflante', 'Random forest': 'Forêt aléatoire',
};
export const same = /^(?:[a-c]|XGBoost)$/;
export const patterns: [RegExp, string][] = [[/^engine (\d)$/, 'moteur $1'], [/^(\d+)%$/, '$1 %']];
export const altFr: Record<number, string> = {
  1: 'Trois capteurs d’un moteur dérivent vers la fin de sa vie. Le modèle en tire une probabilité de panne qui monte pendant les trente derniers cycles.',
  2: 'Une division par ligne mélange les cycles d’un même moteur dans les deux ensembles. Une division par moteur garde chaque moteur dans un seul.',
  3: 'Un signal de pression bruité, sa moyenne et sa dispersion sur dix cycles, et sa variation d’un cycle à l’autre.',
  4: 'Probabilité de panne de vingt moteurs pendant leurs cent derniers cycles, et moment de la première alarme de chacun.',
  5: 'Un seuil plus bas détecte plus de pannes et déclenche plus de fausses alarmes.',
  6: 'Les deux modèles s’appuient surtout sur le taux de dilution. XGBoost se concentre sur trois capteurs, la forêt aléatoire en utilise davantage.',
};
