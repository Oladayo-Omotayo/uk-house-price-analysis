#!/usr/bin/env Rscript
# Companion R analysis for the UK house price project (base R only, no packages).
#
# Purpose: reproduce the headline descriptive statistics and a log-price
# regression in R, mirroring the Python analysis in src/analysis.py.
# Author: Oladayo Omotayo.
#
# Usage (from the repository root, after src/download_data.py has cached the
# processed sample):
#   Rscript src/analysis.R
#
# Note: this script was not executed in the original build environment
# (R was not installed there), so no results are quoted from it in the
# README. All reported metrics come from the verified Python run.

path <- "data/processed/transactions_2026_jan_09.csv.gz"
if (!file.exists(path)) {
  stop("Processed sample not found. Run: python src/download_data.py")
}

sales <- read.csv(gzfile(path), stringsAsFactors = FALSE)
sales <- sales[sales$price >= 10000 & sales$price <= 10000000, ]
sales$log_price <- log(sales$price)
sales$month <- as.integer(format(as.Date(sales$date_of_transfer), "%m"))

cat(sprintf("Sales analysed: %d\n", nrow(sales)))
cat(sprintf("Median price: GBP %s\n",
            format(median(sales$price), big.mark = ",")))
cat(sprintf("Mean price:   GBP %s\n",
            format(round(mean(sales$price)), big.mark = ",")))

cat("\nMedian price by property type (D detached, S semi, T terraced, F flat, O other):\n")
print(aggregate(price ~ property_type, data = sales, median))

cat("\nMedian price by tenure (F freehold, L leasehold):\n")
print(aggregate(price ~ duration, data = sales, median))

cat("\nMedian price by month:\n")
print(aggregate(price ~ month, data = sales, median))

# Counties with at least 500 sales, ranked by median price.
county_n <- table(sales$county)
big <- names(county_n[county_n >= 500])
county_median <- aggregate(price ~ county,
                           data = sales[sales$county %in% big, ], median)
county_median <- county_median[order(county_median$price), ]
cat("\nLowest county medians:\n");  print(head(county_median, 5))
cat("\nHighest county medians:\n"); print(tail(county_median, 5))

# Log-price regression: property type, tenure, new-build flag and month.
# Location is deliberately excluded here; the Python analysis shows how
# much district/town/county target encodings add (R2 0.174 -> 0.635).
model <- lm(log_price ~ property_type + duration + old_new + factor(month),
            data = sales)
cat("\nLog-price regression (no location):\n")
print(summary(model))
cat("\nApproximate percentage effects (exp(coef) - 1):\n")
print(round(exp(coef(model)) - 1, 3))
