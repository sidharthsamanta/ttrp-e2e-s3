# Batch scoring reflection

Scoring loads the saved model without fitting it. Fitting on current inputs can introduce information unavailable at decision time, leak outcomes, and change rankings between identical retries. Training and scoring therefore run as distinct commands.
