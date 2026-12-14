# Bot-Routing für Pull Requests

Der [Router](../.github/workflows/bot-router.yml) wählt einen Bot aus. Der [Worker](../.github/workflows/bot-worker-template.yml) prüft den angeforderten Commit und führt den zugehörigen Vorlagenschritt aus. Die Vorlagen enthalten bislang nur Platzhalter. Sie erzeugen weder KI-Reviews noch Änderungen am Code.

## Bot auswählen

- Setze genau eines der Labels `bot:codex`, `bot:claude` oder `bot:gemini` auf einem offenen PR aus diesem Repository. Lege die Labels bei Bedarf vorher an.
- Der Router reagiert auf das Öffnen, erneute Öffnen, neue Commits, die Freigabe zur Review und das Hinzufügen eines Bot-Labels. Andere Labels lösen keinen zusätzlichen Auftrag aus. Ohne Bot-Label endet die Auswahl erfolgreich. Bei mehreren Bot-Labels bricht sie ab.
- Für Entwürfe und PRs aus Forks gibt es keinen automatischen Start. Wähle für den manuellen Start unter **Actions → Bot Router (GitHub App) → Run workflow** den Branch `main`, die PR-Nummer und den gewünschten Bot. Diese Auswahl gilt unabhängig von den Labels.

Der Worker liest `refs/pull/<Nummer>/head` aus dem Zielrepository und vergleicht den ausgecheckten Commit mit der angeforderten SHA. Das funktioniert auch bei gleichnamigen Branches in Forks. Falls sich der PR inzwischen geändert hat, bricht der Worker ab. Starte die Prüfung für den neuen Stand erneut.

## Betriebsarten

| Secrets im Router | Verhalten |
| --- | --- |
| Beide fehlen | Der Router ruft den Worker direkt über `workflow_call` auf. Dieser benötigt nur Lesezugriff auf den Repository-Inhalt. Das Ergebnis steht im selben Actions-Lauf. |
| Beide vorhanden | Der Router erzeugt ein GitHub-App-Token und sendet `repository_dispatch` mit dem Ereignistyp `bot_requested`. Der Worker startet separat. Bei automatischer Auswahl kommentiert die App die Anforderung im PR. |
| Nur eines vorhanden | Der Router meldet die unvollständige Konfiguration und stoppt vor dem Bot-Auftrag. |

Bei ungültigen App-Zugangsdaten schlägt der App-Aufruf fehl. Der Worker erhält in beiden Betriebsarten nur Leserechte. Er speichert beim Checkout keine Zugangsdaten.

## Optionale GitHub App

1. Erstelle eine GitHub App und installiere sie für `endvater/finreg-agents`.
2. Erlaube der App **Contents → Read and write** für [Repository-Dispatch](https://docs.github.com/en/rest/repos/repos#create-a-repository-dispatch-event) und **Issues → Read and write** für den PR-Kommentar. **Metadata → Read** gehört zu den Standardrechten.
3. Hinterlege unter **Settings → Secrets and variables → Actions** die beiden Repository-Secrets `FINREG_APP_ID` und `FINREG_APP_PRIVATE_KEY`.
4. Prüfe nach einem Auftrag neben dem Router auch den separaten Lauf **Bot Worker (Template)**. Eine erfolgreiche Anforderung bestätigt nur den Versand des Ereignisses.

### Übergabe an den Worker

Der Router übergibt die PR-Nummer `pr_number`, den Bot-Namen `bot` und den erwarteten Commit `head_sha`. Der Dispatch enthält zusätzlich `sender` und `head_ref`. Vor der Ausführung prüft der Worker Bot-Name, Nummer und SHA. Für eine echte Integration müssen die drei Vorlagenschritte durch die jeweiligen Bot-Aufrufe ersetzt werden.
