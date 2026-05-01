python3 -c "
import duckdb
con = duckdb.connect('chicago_crime.duckdb')
print('fact_311_requests:', con.execute('SELECT COUNT(*) FROM fact_311_requests').fetchone())
print('stg_311:', con.execute('SELECT COUNT(*) FROM stg_311').fetchone())
print()
print(con.execute('DESCRIBE stg_311').df().to_string())
print()
print('fact request_ids:', con.execute('SELECT request_id FROM fact_311_requests LIMIT 3').fetchall())
print('stg request_ids:', con.execute('SELECT request_id FROM stg_311 LIMIT 3').fetchall())
"