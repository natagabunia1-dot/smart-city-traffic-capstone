-- Annual traffic analysis

SELECT
    strftime('%Y', date_time) AS year,
    COUNT(*) AS observations,
    COUNT(DISTINCT date_time) AS unique_hours,
    SUM(traffic_volume) AS total_traffic,
    ROUND(AVG(traffic_volume), 2) AS average_traffic
FROM traffic
WHERE strftime('%Y', date_time) BETWEEN '2012' AND '2017'
GROUP BY year
ORDER BY year;

-- Holiday temperature analysis

WITH holiday_dates(year, holiday, holiday_date) AS (
    VALUES
        ('2015', 'New Years Day', '2015-01-01'),
        ('2015', 'Labor Day', '2015-09-07'),
        ('2016', 'New Years Day', '2016-01-01'),
        ('2016', 'Labor Day', '2016-09-05'),
        ('2017', 'New Years Day', '2017-01-01'),
        ('2017', 'Labor Day', '2017-09-04')
)
SELECT
    h.year,
    h.holiday,
    h.holiday_date,
    COUNT(t.date_time) AS observations,
    ROUND(AVG(t.temp), 2) AS average_temp_K,
    ROUND(AVG(t.temp) - 273.15, 2) AS average_temp_C,
    ROUND(AVG(t.traffic_volume), 2) AS average_traffic
FROM holiday_dates h
LEFT JOIN traffic t
    ON DATE(t.date_time) = h.holiday_date
GROUP BY h.year, h.holiday, h.holiday_date
ORDER BY h.holiday, h.year;
