"""
从 Excel 文件读取知识库目录树权限配置，更新到 category_config 表
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import openpyxl
from sqlalchemy import text
from database import SessionLocal, engine
from db.models import Department, CategoryConfig


def get_all_departments():
    """获取所有部门名称到ID的映射"""
    db = SessionLocal()
    try:
        departments = db.query(Department).filter(Department.status == 1).all()
        # 创建部门名称到ID的映射
        dept_map = {}
        for dept in departments:
            dept_map[dept.dept_name] = dept.id
        return dept_map
    finally:
        db.close()


def read_excel_permissions():
    """从 Excel 读取目录树权限配置"""
    excel_path = os.path.join(os.path.dirname(__file__), '..', '..', '知识库映射-0701v2.xlsx')
    wb = openpyxl.load_workbook(excel_path)
    ws = wb['知识中台目录树']
    
    # 存储 category_name -> permission部门名称列表
    category_permissions = {}
    # 存储权限为"中层及以上"的目录名
    middle_above_dirs = set()
    
    for row in ws.iter_rows(min_row=2):  # 跳过表头
        category_path = row[2].value  # 知识中台列
        permission = row[4].value     # 权限列
        
        if category_path and permission:
            # 获取最后一个目录名（路径用/分隔）
            path_parts = category_path.strip().split('/')
            last_dir = path_parts[-1].strip()
            
            # "中层及以上"权限，标记为permission='0'
            if permission == '中层及以上':
                middle_above_dirs.add(last_dir)
                continue
            # 隐藏目录不处理
            if permission == '隐藏这个目录':
                continue
                
            if last_dir not in category_permissions:
                category_permissions[last_dir] = set()
            category_permissions[last_dir].add(permission.strip())
    
    return category_permissions, middle_above_dirs


def update_category_permissions():
    """更新 category_config 表的 permission 字段"""
    # 1. 获取所有部门映射
    dept_map = get_all_departments()
    print(f"找到 {len(dept_map)} 个部门")
    
    # 2. 读取 Excel 权限配置
    category_permissions, middle_above_dirs = read_excel_permissions()
    print(f"找到 {len(category_permissions)} 个分类的部门权限配置")
    print(f"找到 {len(middle_above_dirs)} 个'中层及以上'权限的目录")
    
    # 3. 连接数据库更新
    db = SessionLocal()
    try:
        success_count = 0
        not_found_count = 0
        not_found_categories = []
        
        for category_name, dept_names in category_permissions.items():
            # 查找对应的 category_config 记录
            category = db.query(CategoryConfig).filter(
                CategoryConfig.category_name == category_name
            ).first()
            
            if category:
                # 将部门名称转换为ID
                dept_ids = []
                for dept_name in dept_names:
                    if dept_name in dept_map:
                        dept_ids.append(str(dept_map[dept_name]))
                    else:
                        print(f"  警告: 未找到部门 '{dept_name}'")
                
                if dept_ids:
                    # 更新 permission 字段（逗号分隔的部门ID）
                    category.permission = ','.join(dept_ids)
                    success_count += 1
                    print(f"更新: {category_name} -> 部门ID: {category.permission}")
                else:
                    print(f"跳过: {category_name} (无有效部门ID)")
            else:
                not_found_count += 1
                not_found_categories.append(category_name)
                print(f"未找到分类: {category_name}")
        
        # 处理"中层及以上"权限的目录，设置permission='0'
        middle_above_count = 0
        for dir_name in sorted(middle_above_dirs):
            category = db.query(CategoryConfig).filter(
                CategoryConfig.category_name == dir_name
            ).first()
            if category:
                category.permission = '0'
                middle_above_count += 1
                print(f"更新: {dir_name} -> permission='0' (中层及以上)")
            else:
                print(f"未找到分类: {dir_name}")
        
        # 提交更改
        db.commit()
        print(f"\n更新完成!")
        print(f"部门权限更新: {success_count} 个分类")
        print(f"中层及以上权限更新: {middle_above_count} 个分类")
        print(f"未找到: {not_found_count} 个分类")
        
        if not_found_categories:
            print(f"\n未找到的分类列表:")
            for name in not_found_categories:
                print(f"  - {name}")
                
    except Exception as e:
        db.rollback()
        print(f"更新失败: {e}")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    update_category_permissions()
