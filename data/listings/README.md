# Listing CSVs (public columns only)

One `listings_<collector>.csv` per collector, written by the team's entry form (kept in the private repository). In this public
repository every version of these files, in every commit, holds only the columns the brief allows to publish:
location, price, area, zoning and dates. The listing number (İlan No), URL, block / parcel number, notes and
collector name were removed from the whole history. They are kept only in the report's private appendix.

The cleaned dataset the model was trained on is `data/processed/regression_dataset.csv`; one point per
listing with all attributes is in `data/processed/value_points.*`.
