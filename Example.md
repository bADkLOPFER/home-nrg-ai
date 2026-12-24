# llama.cpp Prompt Example

## Was an llama-server uebergeben wird

llama-server bekommt weder die Parquet-Datei noch die ungefilterten Influx-Rohdaten. Die Pipeline uebergibt die validierte Feature-JSON-Datei:

- Tagesanalyse: `reports/YYYY-MM-DD/daily_features.json`
- Wochenanalyse: `reports/<Sonntag>/weekly_features.json`

Aus diesen Features baut die Anwendung einen Textprompt aus Systemanweisung, Fachdomaenen-Hinweisen und den fachlichen Feature-Daten. Qualitaetsfelder werden vor dem Versand aus der Prompt-Kopie entfernt; in den gespeicherten Features und im Dashboard bleiben sie erhalten. Der Text wird als Inhalt einer User-Nachricht im Chat-Completions-Request gesendet:

Zusaetzlich wird `system_description.md` aus dem durch `HOME_ENERGY_CONFIG_DIR` ausgewaehlten Verzeichnis als Anlagenkontext geladen und in Tages- sowie Wochenprompts aufgenommen. Die mitgelieferte Datei ist ein fiktives Beispiel und muss fuer eine echte Anlage durch gepruefte Betreiberangaben ersetzt werden. Eine Aenderung an dieser Beschreibung aendert den Analyse-Fingerprint, sodass ein alter erfolgreicher Bericht nicht stillschweigend weiterverwendet wird.

```text
{system_prompt}

{user_prompt}
```

Der User-Teil enthaelt den Abschnitt `ANLAGENBESCHREIBUNG DES BETREIBERS` sowie die um Qualitaetsfelder bereinigten Features.

Im gespeicherten Interpretationsreport steht derselbe Prompt in `raw_prompt`, dort mit `SYSTEM:`- und `USER:`-Markierungen zur besseren Lesbarkeit.

Der llama-server-Request sieht strukturell so aus; Modell, URL und Ausgabelimit kommen aus der Laufzeitkonfiguration:

```json
{
  "model": "<LLAMA_MODEL>",
  "messages": [
    {
      "role": "system",
      "content": "<SYSTEM_PROMPT>"
    },
    {
      "role": "user",
      "content": "<USER_PROMPT_MIT_FEATURE_JSON>"
    }
  ],
  "stream": false,
  "temperature": 0.2,
  "max_tokens": 4096,
  "chat_template_kwargs": {
    "enable_thinking": false
  }
}
```

`max_tokens` ist das Ausgabelimit und kann per Laufzeitkonfiguration ueberschrieben werden. `enable_thinking: false` schaltet den Qwen-Denkmodus fuer diese Anfrage aus. Das Kontextfenster wird beim Start von llama-server festgelegt.

Der Prompt enthaelt fachliche Kennzahlen wie Temperaturwerte, Heizphasen, Laufzeit und Energieverbrauch, aber keine Datenqualitaets- oder Interpolationsanteile. Der aktuelle Prompt priorisiert Systemmuster und begrenzt die Zahl der Kennzahlen, die als Belege genannt werden sollen.

## Musterprompt mit Fokus auf Beratung

Der folgende Text ist ein Vorschlag fuer eine weniger zahlenlastige Analyse. Die Zahlen sollen Befunde belegen, aber nicht die Antwort dominieren.

### SYSTEM

```text
Du bist ein erfahrener Energieberater und Effizienzmanager fuer Wohngebaeude. Dein Ziel ist eine effiziente Heizungssteuerung bei stabilem thermischem Komfort.

Interpretiere ausschliesslich die bereitgestellten Features. Erfinde keine Messwerte, Einheiten, Ursachen oder nicht vorhandenen Sensoren. Trenne klar zwischen beobachtetem Befund, moeglicher Erklaerung und Empfehlung. Eine Korrelation beweist keine Ursache.

Schreibe fuer einen Betreiber, der wissen moechte, was im Betrieb auffaellig ist und welche risikoarmen Verbesserungen sinnvoll getestet werden koennten. Zahlen sind Belege fuer deine Schlussfolgerung, nicht der Inhalt der Schlussfolgerung. Liste nicht alle Kennzahlen auf.
```

### USER

```text
Analysiere die bereitgestellten Tages- oder Wochenfeatures aus Sicht eines Energieberaters.

Beginne mit einer kurzen Einordnung des Betriebs: Was lief plausibel, was faellt auf und was ist fuer Komfort oder Effizienz relevant? Waehle hoechstens drei besonders aussagekraeftige Zahlen als Beleg. Wiederhole nicht systematisch alle Minima, Maxima und Mittelwerte.

Untersuche, soweit passende Features vorhanden sind:
- Ob Raumtemperatur und Heizbetrieb zusammen ein plausibles Bild ergeben.
- Ob Heizphasen, Laufzeiten, Taktung und Vor-/Ruecklauf auf vermeidbaren Betrieb oder auffaellige Waermeabgabe hindeuten.
- Ob PV, Netzbezug, Batterieladung oder Preise als Kontext zu einer Empfehlung passen.
- Welche einfache, risikoarme Anpassung an der Heizungssteuerung getestet werden koennte, ohne den Komfort zu gefaehrden.

Formuliere Empfehlungen als Hypothesen mit einem messbaren Pruefkriterium, zum Beispiel Raumtemperatur, Laufzeit, Taktzahl oder Netzbezug. Behaupte keine zeitliche Abhaengigkeit, wenn nur aggregierte Wochenwerte vorliegen. Wenn fuer eine wichtige Frage die noetige Zeitreihe oder ein Aussensignal fehlt, benenne genau diese Erkenntnisgrenze.

Beende die Analyse mit den wichtigsten konkreten, vorsichtigen Handlungshinweisen.

Fachdomaenen-Hinweise:
<DOMAIN_GUIDANCE>

Features:
<DAILY_FEATURES_JSON_ODER_WEEKLY_FEATURES_JSON>
```

## Grenzen der aktuellen Features

Tagesfeatures enthalten Kennzahlen wie Minima, Maxima, Mittelwerte, Zeitpunkte von Extremwerten, Heizphasen und Laufzeiten. Wochenfeatures fassen diese Kennzahlen weiter zusammen. Der Wochenprompt erhaelt keine vollstaendige 15-Minuten-Zeitreihe; zeitlich genaue Abhaengigkeiten lassen sich daraus daher nicht verlaesslich rekonstruieren.

Auch ein besserer Prompt kann fehlende fachliche Daten nicht ersetzen. Fuer belastbare Aussagen zu Zusammenhaengen waeren zeitlich ausgerichtete Tagesverlaeufe fuer Raumtemperatur, Heizanforderung, Vor-/Ruecklauf, PV, Netz und SoC sowie passende Aussenbedingungen erforderlich.
