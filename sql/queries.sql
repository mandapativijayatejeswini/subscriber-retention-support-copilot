-- Q1 revenue by plan (successful recharges only)
SELECT p.plan_name, SUM(r.amount_inr) revenue_inr, AVG(r.amount_inr) avg_recharge_inr,
       COUNT(DISTINCT s.subscriber_id) subscribers
FROM recharges r JOIN subscribers s USING(subscriber_id) JOIN plans p USING(plan_id)
WHERE lower(r.status)='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC;

-- Q2 subscribers with no successful recharge
SELECT s.subscriber_id FROM subscribers s LEFT JOIN
(SELECT DISTINCT subscriber_id FROM recharges WHERE lower(status)='success') r USING(subscriber_id)
WHERE r.subscriber_id IS NULL;

-- Q3 ranks within city; ROW_NUMBER breaks ties by subscriber id
WITH totals AS (SELECT s.subscriber_id,s.city,SUM(r.amount_inr) total
FROM subscribers s JOIN recharges r USING(subscriber_id) WHERE lower(r.status)='success'
GROUP BY s.subscriber_id,s.city)
SELECT *, RANK() OVER(PARTITION BY city ORDER BY total DESC) rnk,
DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) dense_rnk,
ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) row_num
FROM totals;

-- Q4 running total for TP00010
SELECT recharge_id,recharge_date,amount_inr,
SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id) running_total
FROM recharges WHERE subscriber_id='TP00010' AND lower(status)='success';
